# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.40 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.40) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.375 | 426.379 | 1.752 | 1.021 |
| Parakeet (comprehension) | 31.383 | 425.097 | 0.616 | 0.716 |
| Parakeet (par.* combinators) | 31.325 | 426.438 | 1.172 | 0.722 |
| Parakeet (par.map) | 31.369 | 425.181 | 0.575 | 0.728 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.368 | — | 0.207 | — |
| torch.compile | 18.814 | — | 8.887 | — |
| torch.compile (broadcast) | 74.637 | — | 6.869 | — |
| JAX jit | 130.573 | — | 0.502 | — |
| JAX jit (blocked GEMM) | 26.339 | 488.243 | 2.854 | 0.599 |
| Faiss (IndexFlatL2) | 17.752 | 244.597 | 0.085 | 0.385 |
| PyKeOps | 43.266 | 1,308.647 | 0.179 | 5.061 |
| Numba (parallel) | — | 1,908.170 | — | 3.152 |
| SciPy (cKDTree) | — | 3,738.484 | — | 4.222 |
| scikit-learn (brute) | — | 3,958.041 | — | 3.952 |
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
| Parakeet (NumPy style) · untiled | 7.920 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.650 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.962 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.729 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.659 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.735 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.697 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.787 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.423 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.072 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.730 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.973 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.686 | 840.769 | 2.743 | 1.650 |
| Parakeet (par.nn helpers) | 66.683 | 850.179 | 0.647 | 1.469 |
| Parakeet (comprehension) | 66.623 | 839.594 | 1.580 | 1.564 |
| Parakeet (par.* combinators) | 66.749 | 834.319 | 0.702 | 1.527 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.002 | — | 0.112 | — |
| torch.compile | 40.424 | — | 4.729 | — |
| torch.compile (broadcast) | 96.655 | — | 3.998 | — |
| JAX jit | 155.533 | — | 9.834 | — |
| JAX jit (blocked GEMM) | 55.771 | 1,496.594 | 2.375 | 1.969 |
| PyKeOps | 47.104 | 2,524.688 | 0.162 | 6.284 |
| Numba (parallel) | — | 2,797.497 | — | 3.844 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 22.133 | 396.511 | 4.923 | 1.014 |
| Parakeet (par.nn helpers) | 17.283 | 396.865 | 0.545 | 1.012 |
| Parakeet (par.* combinators) | 17.059 | 395.332 | 4.693 | 1.163 |
| CuPy | 129.187 | — | 5.782 | — |
| PyTorch SDPA | 12.721 | 24,394.999 | 0.021 | 25.260 |
| torch.compile | 12.869 | — | 0.141 | — |
| JAX jit | 26.584 | — | 4.520 | — |
| JAX jit (causal SDPA) | 26.595 | 2,696.416 | 0.716 | 2.381 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.557 | 4.666 | 0.553 | 0.257 |
| Parakeet (comprehension) | 13.453 | 4.567 | 0.373 | 0.241 |
| Parakeet (NumPy broadcast) | 13.464 | 4.719 | 0.330 | 0.249 |
| Parakeet (for loop) | 13.467 | 4.613 | 0.379 | 0.244 |
| CuPy | 26.420 | — | 1.071 | — |
| PyTorch (scatter_add) | 26.431 | 84.167 | 0.082 | 0.085 |
| torch.compile | 13.324 | — | 0.904 | — |
| JAX jit | 16.832 | — | 0.218 | — |
| JAX jit (segment sum) | 16.689 | 90.141 | 0.188 | 0.137 |
| Numba (parallel) | — | 23.997 | — | 1.306 |
| Numba (serial) | — | 52.549 | — | 0.526 |
| NumPy | — | 137.543 | — | 0.138 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 113.699 | Not run on this backend | 1.921 | — |
| Parakeet (BFS->DFS, CUDA) | 114.204 | Not run on this backend | 1.912 | — |
| XGBoost (CUDA hist, 1 tree) | 7.489 | — | 0.066 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.051 | — | 0.724 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 6.944 | — | 0.918 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.481 | — | 0.806 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.833 | — | 1.116 |
| scikit-learn (HistGB) | — | 161.148 | — | 0.194 |
| LightGBM (1 tree) | — | 2.770 | — | 0.702 |
| XGBoost (hist, 1 tree) | — | 1.900 | — | 0.343 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.943 | Not run on this backend | 0.068 | — |
| Parakeet (BFS->DFS, CUDA) | 66.417 | Not run on this backend | 0.068 | — |
| XGBoost (CUDA hist, 1 tree) | 8.005 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.377 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.138 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.295 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.268 | — | 0.004 |
| scikit-learn (HistGB) | — | 162.806 | — | 0.162 |
| LightGBM (1 tree) | — | 3.897 | — | 0.019 |
| XGBoost (hist, 1 tree) | — | 1.702 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.944 | 761.169 | 2.919 | 1.176 |
| Parakeet (par.nn helpers) | 39.021 | 760.443 | 0.274 | 1.153 |
| Parakeet (par.* combinators) | 39.078 | 761.025 | 0.726 | 1.274 |
| CuPy | 76.824 | — | 0.730 | — |
| PyTorch (cross_entropy) | 21.836 | 794.624 | 0.025 | 0.804 |
| torch.compile | 12.707 | — | 2.172 | — |
| JAX jit | 17.214 | — | 5.832 | — |
| JAX jit (blocked logsumexp) | 25.471 | 880.122 | 1.823 | 1.201 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.521 | 11.414 | 0.458 | 0.116 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.166 | 16.762 | 10.338 | 6.813 | 6.1e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.490 | 17.613 | 6.667 | 7.033 | 5e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.205 | Not run on this backend | 10.581 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.294 | Not run on this backend | 7.573 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.137 | 8.040 | 16.376 | 18.212 | 7e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.188 | — | 8.883 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.303 | — | 9.821 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.267 | 11.696 | 58.226 | 0.576 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.739 | — | 19.153 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.909 | 60.543 | 0.033 | 0.088 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 9.890 | 88.399 | 9.667 | 10.307 | 1.6e-07 | 1.8e-07 | 175 |
| Parakeet par.nn.Module FP32 | 10.306 | 91.060 | 7.322 | 10.619 | 1.6e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.635 | Not run on this backend | 8.353 | — | 7.8e-05 | — | 179 |
| Parakeet par.nn.Module TF32 | 6.065 | Not run on this backend | 5.627 | — | 7.8e-05 | — | 188 |
| torch.compile FP32 | 9.001 | 45.595 | 12.593 | 8.327 | 1.7e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.886 | — | 8.908 | — | 7.6e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.155 | — | 9.356 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.708 | 113.379 | 79.798 | 1.151 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.789 | — | 25.566 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.850 | 373.060 | 0.070 | 0.519 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 48.544 | 369.976 | 8.717 | 13.922 | 1.7e-07 | 1.4e-07 | 231 |
| Parakeet par.nn.Module FP32 | 48.989 | 372.079 | 8.598 | 15.190 | 1.7e-07 | 1.4e-07 | 243 |
| Parakeet NumPy functional TF32 | 16.483 | Not run on this backend | 6.207 | — | 8.2e-05 (4 outlier leaves) | — | 240 |
| Parakeet par.nn.Module TF32 | 16.197 | Not run on this backend | 5.446 | — | 8.2e-05 (6 outlier leaves) | — | 253 |
| torch.compile FP32 | 45.464 | 247.533 | 15.432 | 11.485 | 1.7e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.932 | — | 14.611 | — | 8.2e-05 (4 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.885 | — | 11.701 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.595 | 517.764 | 81.364 | 1.456 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 18.256 | — | 27.970 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.40/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 16.451 | 0.494 |
| Parakeet TF32 PTX | 5.474 | 21.163 |
| Parakeet TF32 NVRTC | 5.643 | 12.544 |
| Parakeet TF32 nvcc | 6.096 | 18.164 |
| torch.compile FP32 | 9.561 | 15.228 |
| torch.compile TF32 | 7.620 | 10.095 |
| torch.compile SDPA TF32 | 7.526 | 9.465 |
| JAX jit FP32 | 12.259 | 83.169 |
| JAX jit TF32 | 6.204 | 26.473 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 17.835 | 1,537.516 | 0.686 | 2.332 |
| Parakeet (2D comprehension) | 15.851 | 1,474.572 | 0.444 | 1.737 |
| PyTorch (CUDA eager) | 377.257 | — | 0.425 | — |
| PyTorch (CUDA torch.compile) | 17.703 | — | 200.061 | — |
| JAX (CUDA jit) | 44.676 | — | 8.485 | — |
| Numba (parallel) | — | 1,161.943 | — | 2.032 |
| PyTorch (shifted stencil) | — | 17,341.889 | — | 16.148 |
| JAX (jit shifted stencil) | — | 4,270.925 | — | 3.982 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.386 | 482.902 | 2.770 | 1.330 |
| Parakeet (online parfor, O(N) mem) | 850.723 | 741.370 | 1.463 | 1.571 |
| PyTorch (CUDA eager) | 54.797 | — | 0.311 | — |
| PyTorch (CUDA torch.compile) | 17.269 | — | 27.347 | — |
| JAX (CUDA jit) | 14.486 | — | 5.219 | — |
| SciPy (cdist + logsumexp) | — | 25,137.005 | — | 25.256 |
| Numba (parallel online) | — | 1,197.851 | — | 2.491 |
| PyTorch (cdist + logsumexp) | — | 2,157.301 | — | 2.164 |
| JAX (jit + logsumexp) | — | 463.797 | — | 0.529 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.706 | 126.696 | 0.312 | 0.303 |
| Parakeet (NumPy vectorized) | 9.993 | 126.919 | 1.074 | 0.440 |
| PyTorch (CUDA eager) | 1,027.230 | — | 1.028 | — |
| JAX (CUDA jit) | 41.356 | — | 0.211 | — |
| NumPy (vectorized RK4) | — | 69,579.024 | — | 69.219 |
| Numba (parallel) | — | 744.876 | — | 1.242 |
| PyTorch (vectorized RK4) | — | 5,262.720 | — | 5.508 |
| JAX (jit + fori_loop) | — | 8,084.498 | — | 9.491 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 806.153 | 262.013 | 1.671 | 0.614 |
| Parakeet (par.value_and_grad) | 81.168 | 265.064 | 0.805 | 0.719 |
| Parakeet (closed-form grad) | 81.737 | 261.859 | 0.637 | 0.666 |
| PyTorch (CUDA autograd) | 42.150 | — | 0.111 | — |
| JAX (CUDA jit + value_and_grad) | 37.768 | — | 0.505 | — |
| NumPy (vectorized GD) | — | 949.308 | — | 0.889 |
| Numba (parallel) | — | 269.333 | — | 1.270 |
| PyTorch (autograd GD) | — | 543.589 | — | 0.544 |
| JAX (jit + value_and_grad) | — | 2,431.646 | — | 2.603 |
| scikit-learn (L-BFGS solver) | — | 292.321 | — | 0.283 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.674 | 8.040 | 0.371 | 0.443 |
| JAX (sorted segment sum) | 6.806 | — | 0.214 | — |
| Parakeet (comprehension) | Not run on this backend | 8.587 | — | 0.217 |
| Parakeet (loop, 1T) | Not run on this backend | 8.066 | — | 0.229 |
| SciPy (scipy.sparse CSR) | — | 58.294 | — | 0.063 |
| Numba (parallel) | — | 4.507 | — | 1.599 |
| PyTorch (sparse CSR mm) | — | 9.585 | — | 0.012 |
| JAX (jit segment_sum) | — | 130.891 | — | 0.241 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.694 | 1.896 | 0.610 | 0.177 |
| JAX (batched anti-diagonals) | 4.821 | — | 0.173 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.524 | — | 0.228 |
| Numba (parallel) | — | 1.806 | — | 0.687 |
| NumPy (anti-diagonal batched) | — | 527.998 | — | 0.542 |
| PyTorch (anti-diagonal batched) | — | 132.684 | — | 0.147 |
| JAX (vmap + lax.scan) | — | 92.068 | — | 0.345 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.230 | 0.763 | 0.784 | 0.247 |
| JAX (jit + lax.scan) | 3.692 | 42.698 | 0.173 | 0.184 |
| NumPy (batched vectorized) | — | 463.081 | — | 0.484 |
| Numba (parallel) | — | 1.748 | — | 1.019 |
| PyTorch (batched vectorized) | — | 44.564 | — | 0.048 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.184 | 6.337 | 0.510 | 2.061 |
| Parakeet (par.map) | 0.181 | Not run on this backend | 0.280 | — |
| Parakeet (comprehension) | 0.182 | 3.279 | 0.271 | 0.129 |
| PyTorch (torch.compile) | 0.185 | — | 4.240 | — |
| PyTorch (eager) | 0.762 | — | 0.054 | — |
| JAX (jit) | 0.239 | — | 0.199 | — |
| Parakeet (par operators) | Not run on this backend | 3.307 | — | 0.131 |
| Parakeet (loop, 1T) | Not run on this backend | 3.368 | — | 0.130 |
| NumPy (broadcast) | — | 115.736 | — | 0.143 |
| Numba (parallel) | — | 10.884 | — | 1.605 |
| Numba (1T) | — | 85.464 | — | 0.295 |
| PyTorch (CPU) | — | 336.985 | — | 0.344 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.180 | Not run on this backend | 0.248 | — |
| Parakeet (comprehension) | 0.180 | 3.576 | 0.286 | 0.125 |
| JAX (jit) | 4.475 | — | 0.093 | — |
| Parakeet (par operators) | Not run on this backend | 3.582 | — | 0.125 |
| Parakeet (loop, 1T) | Not run on this backend | 105.973 | — | 0.203 |
| NumPy (vectorized) | — | 1,292.190 | — | 1.270 |
| Numba (parallel) | — | 7.506 | — | 0.471 |
| Numba (1T) | — | 101.136 | — | 0.266 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.270 | Not run on this backend | 0.519 | — |
| Parakeet (NumPy) | 0.268 | 0.701 | 0.458 | 0.153 |
| Parakeet (comprehension) | 0.268 | 0.696 | 0.564 | 0.163 |
| PyTorch (torch.compile) | 0.587 | — | 1.203 | — |
| JAX (jit) | 0.451 | — | 2.238 | — |
| Parakeet (par operators) | Not run on this backend | 0.393 | — | 0.250 |
| Parakeet (loop, 1T) | Not run on this backend | 18.372 | — | 0.233 |
| NumPy (broadcast) | — | 848.399 | — | 0.854 |
| Numba (parallel) | — | 2.003 | — | 0.414 |
| PyTorch (broadcast) | — | 142.493 | — | 0.171 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.409 | 2.639 | 0.407 | 0.239 |
| Parakeet (par.parfor) | 0.381 | Not run on this backend | 0.359 | — |
| Parakeet (comprehension) | 0.377 | 2.604 | 0.373 | 0.271 |
| PyTorch (torch.compile) | 0.387 | — | 3.932 | — |
| JAX (jit) | 2.144 | — | 0.094 | — |
| Parakeet (par operators) | Not run on this backend | 2.633 | — | 0.216 |
| Parakeet (loop, 1T) | Not run on this backend | 5.785 | — | 0.256 |
| NumPy (slicing) | — | 39.284 | — | 0.037 |
| Numba (parallel) | — | 1.248 | — | 0.624 |
| PyTorch (conv2d) | — | 151.103 | — | 0.159 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.662 | Not run on this backend | 0.371 | — |
| JAX (associative_scan) | 1.161 | — | 1.128 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.427 | — | 0.442 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.644 | — | 0.295 |
| Parakeet (1T) | Not run on this backend | 27.769 | — | 0.286 |
| SciPy (lfilter) | — | 110.628 | — | 0.112 |
| Numba (1T) | — | 37.107 | — | 0.147 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.634 | 10.575 | 1.076 | 0.709 |
| Parakeet (comprehension) | 1.638 | 10.469 | 0.934 | 0.630 |
| PyTorch (torch.compile) | 0.785 | — | 2.163 | — |
| JAX (jit) | 0.956 | — | 0.487 | — |
| Parakeet (loop, 1T) | Not run on this backend | 83.623 | — | 0.344 |
| NumPy (matmul + add.at) | — | 140.960 | — | 0.151 |
| Numba (parallel) | — | 10.285 | — | 2.270 |
| PyTorch (cdist + scatter) | — | 104.960 | — | 0.120 |
| scikit-learn (KMeans, 1 iter) | — | 28.038 | — | 0.052 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.40/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.870 | Not run on this backend | 0.558 | — |
| Parakeet (Biotite sequences to score) | 12.107 | 2.304 | 0.755 | 0.371 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.445 | — | 0.269 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.923 | — | 0.716 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.157 | — | 0.573 |
| Biopython (C PairwiseAligner) | — | 13.159 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.311 | — | 0.023 |
| parasail (C SIMD) | — | 9.901 | — | 0.010 |
| Numba (parallel) | — | 0.332 | — | 1.133 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.574 | Not run on this backend | 0.693 | — |
| Parakeet (list[str] to result) | 2.266 | 0.684 | 0.663 | 0.221 |
| Parakeet (pandas Arrow strings to result) | 2.378 | 0.626 | 0.388 | 0.213 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.284 | — | 0.426 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.661 | — | 0.170 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.729 | — | 0.164 |
| edlib (C++ Myers) | — | 6.219 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.766 | — | 0.005 |
| Numba (parallel) | — | 0.138 | — | 1.730 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.206 | Not run on this backend | 1.136 | — |
| PyTorch (torch.compile float32) | 0.876 | — | 3.214 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.285 | — | 0.883 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.816 | — | 0.312 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.322 | — | 0.172 |
| RDKit (C++ BulkTanimoto) | — | 285.428 | — | 0.285 |
| Numba (parallel) | — | 1.404 | — | 0.684 |
| SciPy (cdist jaccard) | — | 7,780.746 | — | 7.782 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.586 | Not run on this backend | 6.000 | — |
| Parakeet (comprehension) | 0.651 | Not run on this backend | 5.620 | — |
| Parakeet (Biotite atoms to result) | 2.402 | Not run on this backend | 5.607 | — |
| PyTorch (batched SVD) | 2.208 | 6.355 | 0.971 | 0.009 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.385 | — | 2.473 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.418 | — | 2.189 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.322 | — | 1.602 |
| NumPy (batched SVD) | — | 24.626 | — | 0.028 |
| Biotite (batched f32) | — | 22.505 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.157 | — | 2.290 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.430 | Not run on this backend | 0.322 | — |
| PyTorch (scatter_add) | 0.979 | — | 0.027 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 3.666 | — | 0.209 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.089 | — | 0.343 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.672 | — | 0.157 |
| NumPy (6× bincount) | — | 46.256 | — | 0.051 |
| Numba (1T) | — | 19.072 | — | 0.224 |
| Numba (parallel) | — | 11.313 | — | 1.741 |
| PyTorch (scatter) | — | 18.528 | — | 0.016 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.133 | 1.014 | 0.542 | 0.267 |
| Parakeet (par.parfor) | 0.134 | 0.758 | 0.765 | 0.206 |
| Parakeet (NumPy) | 0.310 | 1.565 | 1.729 | 0.847 |
| Parakeet (Biotite atoms to result) | 3.107 | Not run on this backend | 2.354 | — |
| PyTorch (torch.compile) | 0.161 | — | 2.182 | — |
| JAX (jit) | 0.198 | — | 0.447 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.152 | — | 0.207 |
| NumPy (broadcast) | — | 36.592 | — | 0.046 |
| Biotite (dihedral) | — | 38.015 | — | 0.039 |
| Numba (parallel) | — | 0.352 | — | 1.044 |
| PyTorch (vectorized) | — | 5.555 | — | 0.007 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.055 | — | 1.163 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.970 | Not run on this backend | 0.591 | — |
| Parakeet (filter_pairs) | 1.894 | Not run on this backend | 0.629 | — |
| Parakeet (Biotite atoms to result) | 4.391 | 2.203 | 0.523 | 0.261 |
| PyTorch (cdist + nonzero) | 1.090 | — | 0.047 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.683 | — | 0.759 |
| Parakeet (filtered comprehension) | Not run on this backend | 0.976 | — | 0.219 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.801 | — | 0.205 |
| Parakeet (loop, 1T) | Not run on this backend | 18.324 | — | 0.204 |
| SciPy (cKDTree.query_pairs) | — | 5.379 | — | 0.005 |
| Biotite (CellList) | — | 6.533 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.165 | — | 0.952 |
| SciPy (cdist full matrix) | — | 104.759 | — | 0.107 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 176.821 | 66.632 | 1.026 | 0.444 |
| Parakeet (FASTQ text pairs to result) | 223.839 | 73.710 | 0.960 | 0.422 |
| Parakeet (read comprehension) | Not run on this backend | 71.357 | — | 0.531 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 421.349 | — | 0.803 |
| Numba (parallel rolling) | — | 585.440 | — | 3.379 |
| Biotite (KmerAlphabet) | — | 4,081.635 | — | 4.183 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.614 | Not run on this backend | 1.074 | — |
| Parakeet (list[str] to result) | 8.764 | 1.465 | 0.320 | 0.133 |
| Parakeet (packed, multicore) | Not run on this backend | 0.532 | — | 0.470 |
| Parakeet (packed, 1T) | Not run on this backend | 9.955 | — | 0.395 |
| Numba (same unitig scoring, parallel) | — | 0.431 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.785 | Not run on this backend | 1.136 | — |
| Parakeet (list[str] to abundance) | 32.415 | 16.829 | 1.121 | 0.670 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 5.634 | — | 0.630 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 95.229 | — | 0.615 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 76.276 | — | 0.562 |
| Numba (parallel EC + EM) | — | 9.201 | — | 3.681 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.709 | 1.476 | 2.860 | 1.113 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.506 | — | 1.432 |
| Parakeet (1T) | Not run on this backend | 21.655 | — | 0.024 |
| Numba (parallel, 32T) | — | 41.993 | — | 9.922 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,880.968 | — | 1.891 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.915 | 1.153 | 1.577 | 0.583 |
| Parakeet (pandas, dense keys) | 2.794 | 1.227 | 0.743 | 0.503 |
| Parakeet (SeriesGroupBy .agg) | 2.881 | 1.334 | 0.543 | 0.499 |
| Parakeet (pandas, dynamic keys) | 4.881 | 1.881 | 1.376 | 0.648 |
| Parakeet (direct pd.DataFrame) | 5.637 | 2.413 | 0.801 | 0.555 |
| pandas (eager) | — | 14.603 | — | 0.021 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.990 | 2.414 | 1.906 | 0.925 |
| Parakeet (direct pd.DataFrame) | 7.359 | 3.535 | 1.365 | 0.946 |
| pandas (eager) | — | 27.950 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.199 | 1.644 | 1.170 | 0.602 |
| Parakeet (direct pd.DataFrame) | 11.741 | 3.208 | 1.208 | 0.598 |
| pandas (eager) | — | 8.925 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.788 | 1.277 | 0.517 | 0.169 |
| Parakeet (direct pd.DataFrame) | 3.677 | 1.992 | 0.292 | 0.231 |
| pandas (eager) | — | 4.987 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.795 | 1.838 | 1.318 | 0.453 |
| Parakeet (direct pd.Series) | 4.912 | 1.952 | 0.675 | 0.447 |
| pandas (eager) | — | 23.907 | — | 0.031 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.724 | 4.350 | 0.898 | 0.273 |
| Parakeet (direct pd.Series) | 9.066 | 4.630 | 0.466 | 0.272 |
| pandas (eager) | — | 35.747 | — | 0.040 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.902 | 0.805 | 0.386 | 0.201 |
| Parakeet (direct pd.Series Arrow) | 3.034 | 1.003 | 0.255 | 0.202 |
| pandas (eager, object str) | — | 18.404 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.554 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.646 | 5.165 | 0.557 | 0.304 |
| Parakeet (direct pd.Series Float64) | 11.419 | 6.018 | 0.406 | 0.308 |
| pandas (eager) | — | 24.008 | — | 0.026 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.531 | 1.244 | 0.349 | 0.349 |
| Parakeet (direct pd.DataFrame) | 3.357 | 1.565 | 0.240 | 0.214 |
| pandas (eager) | — | 19.655 | — | 0.026 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.897 | 0.197 | 0.239 | 0.134 |
| Python class + NumPy (eager) | — | 3.145 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.198 | 1.908 | 0.206 | 0.111 |
| Parakeet (Alphabet LUT) | 3.371 | 0.562 | 0.195 | 0.109 |
| Parakeet (loop) | 2.836 | Not run on this backend | 0.206 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.207 | — | 0.149 |
| NumPy (broadcast) | — | 8.463 | — | 0.009 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.912 | 0.286 | 1.660 | 0.893 |
| pandas (eager) | — | 0.356 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.007 | 0.472 | 0.274 | 0.158 |
| pandas (eager) | — | 1.333 | — | 0.003 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.466 | 1.110 | 0.333 | 0.158 |
| pandas (eager) | — | 5.885 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.561 | 0.723 | 0.551 | 0.382 |
| pandas (eager) | — | 3.140 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.196 | 0.499 |
| Parakeet (comprehension) | 0.169 | 0.291 |
| Parakeet (par.* combinators) | 0.169 | 0.295 |
| Parakeet (par.map) | 0.170 | 0.289 |
| Parakeet (for loop) | 0.169 | 0.297 |
| Numba (parallel) | 0.038 | 0.858 |
| Faiss (IndexFlatL2) | 0.044 | 0.001 |
| SciPy (cKDTree) | 2.215 | 0.003 |
| scikit-learn (brute) | 2.817 | 0.010 |
| PyKeOps | 0.062 | 3.769 |
| PyTorch (cdist) | 57.658 | 0.051 |
| NumPy | 7.270 | 0.009 |
| JAX jit (blocked GEMM) | 1.307 | 0.100 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.007 | 0.817 |
| Parakeet (par.nn helpers) | 0.963 | 0.623 |
| Parakeet (comprehension) | 0.953 | 0.729 |
| Parakeet (par.* combinators) | 0.897 | 0.704 |
| Parakeet (for loop) | 0.447 | 0.205 |
| Numba (parallel) | 6.001 | 1.118 |
| PyKeOps | 0.157 | 3.786 |
| SciPy (cdist) | 1.313 | 0.004 |
| PyTorch (cdist) | 73.959 | 0.087 |
| NumPy | 7.872 | 0.008 |
| JAX jit (blocked GEMM) | 0.532 | 0.052 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.850 | 0.032 |
| Parakeet (comprehension) | 0.844 | 0.001 |
| Parakeet (par.* combinators) | 0.846 | 0.002 |
| Parakeet (par.map) | 0.843 | 0.001 |
| Parakeet (for loop) | 0.838 | 0.001 |
| Numba (parallel) | 3.460 | 0.003 |
| Faiss (IndexFlatL2) | 0.667 | 0.007 |
| SciPy (cKDTree) | 9.370 | 0.011 |
| scikit-learn (brute) | 113.258 | 0.093 |
| PyKeOps | 5.998 | 0.009 |
| PyTorch (cdist) | 83.304 | 0.062 |
| NumPy | 305.457 | 0.307 |
| JAX jit (blocked GEMM) | 3.197 | 0.063 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.137 | 0.004 |
| Parakeet (par.nn helpers) | 3.130 | 0.004 |
| Parakeet (comprehension) | 3.131 | 0.004 |
| Parakeet (par.* combinators) | 3.133 | 0.004 |
| Parakeet (for loop) | 3.967 | 0.004 |
| Numba (parallel) | 4.833 | 0.011 |
| PyKeOps | 4.574 | 0.005 |
| SciPy (cdist) | 71.507 | 0.076 |
| PyTorch (cdist) | 78.054 | 0.155 |
| NumPy | 326.683 | 0.326 |
| JAX jit (blocked GEMM) | 3.979 | 0.103 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.967 | 0.599 |
| Parakeet (par.nn helpers) | 0.920 | 0.599 |
| Parakeet (par.* combinators) | 0.854 | 0.740 |
| PyTorch SDPA | 147.587 | 0.452 |
| NumPy | 4.314 | 0.097 |
| JAX jit (causal SDPA) | 1.036 | 0.095 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.596 | 0.403 |
| Parakeet (par.nn helpers) | 1.594 | 0.394 |
| Parakeet (par.* combinators) | 1.592 | 0.507 |
| PyTorch (cross_entropy) | 11.999 | 0.013 |
| NumPy | 2.026 | 0.009 |
| JAX jit (blocked logsumexp) | 1.799 | 0.105 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.358 | 0.250 |
| Parakeet (comprehension) | 0.354 | 0.238 |
| Parakeet (NumPy broadcast) | 0.356 | 0.246 |
| Parakeet (for loop) | 0.368 | 0.238 |
| Numba (parallel) | 17.999 | 1.485 |
| Numba (serial) | 0.295 | 0.294 |
| PyTorch (scatter_add) | 0.514 | 0.001 |
| NumPy | 0.733 | 0.001 |
| JAX jit (segment sum) | 0.409 | 0.059 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.40 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`18e3ff400ae1`](https://github.com/iskandr/parakeet/commit/18e3ff400ae18e4eefdd0ed15ea30214a5229c31).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.13.0+cu129, 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.13.0+cpu | 0.12.1 |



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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.40/benchmarks)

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
| Parakeet (planned) | 0.147 | 0.445 | 0.907 | 0.377 |
| Parakeet (source order) | 0.151 | 0.443 | 0.369 | 0.159 |
| JAX jit (factored) | 0.134 | 0.415 | 0.203 | 0.147 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.124 | 0.279 | 0.649 | 0.131 |
| Parakeet (source order) | 0.891 | 0.184 | 0.499 | 0.114 |
| JAX jit (factored) | 0.102 | 0.098 | 0.164 | 0.035 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.131 | 0.246 | 0.659 | 0.145 |
| Parakeet (source order) | 0.720 | 0.298 | 0.568 | 0.132 |
| JAX jit (factored) | 0.109 | 0.229 | 0.148 | 0.049 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.229 | 0.516 | 1.263 | 0.166 |
| Parakeet (separate projections) | 0.242 | 0.521 | 1.874 | 0.161 |
| JAX jit (factored) | 0.274 | 1.728 | 6.200 | 0.060 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.123 | Not run on this backend | 0.395 | — |
| Parakeet (NVRTC) | 0.120 | Not run on this backend | 0.114 | — |
| JAX jit | 0.160 | 0.164 | 0.109 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.217 | — | 0.250 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.461 | 1.691 | 0.974 | 0.546 |
| JAX jit (sorted segment reductions) | 0.507 | 5.072 | 0.333 | 0.194 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.654 | 1.371 | 0.399 | 0.280 |
| JAX jit (rolling hyperplane JVP) | 3.079 | 4.564 | 0.162 | 0.191 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.669 | 1.331 | 0.653 | 0.519 |
| JAX jit (rolling hyperplanes) | 3.352 | 1.627 | 0.162 | 0.138 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.013 | 0.311 | 0.599 | 0.427 |
| Parakeet (Arrow input) | 1.757 | 0.683 | 0.456 | 0.261 |
| pandas Categorical | — | 0.069 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.122 | 0.169 | 0.214 | 0.104 |
| JAX jit (static dictionary) | 0.091 | 0.101 | 0.223 | 0.135 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.533 | 0.463 | 0.305 |
| JAX jit (packed gather) | 0.125 | 0.180 | 0.105 | 0.050 |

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
| Parakeet | 0.493 | 0.824 | 2.622 | 0.325 |
| PyTorch matmul | 0.045 | 41.815 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.498 | 0.599 | 1.821 | 0.594 |
| PyTorch matmul | 0.073 | 10.088 | 0.000 | 0.011 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.506 | 0.789 | 2.450 | 0.240 |
| PyTorch matmul | 0.037 | 0.165 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.516 | 0.436 | 1.627 | 0.436 |
| PyTorch matmul | 0.072 | 0.083 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.830 | 1.391 | 0.006 | 0.366 |
| PyTorch eager | 0.491 | 1.139 | 0.001 | 0.001 |
| torch.compile | 0.551 | 0.471 | 1.539 | 1.764 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.518 | 22.473 | 10.007 | 5.153 |
| PyTorch eager | 6.329 | 10.559 | 0.007 | 0.015 |
| torch.compile | 2.956 | 6.077 | 11.253 | 5.221 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.520 | 0.693 | 3.636 | 0.670 |
| PyTorch eager | 0.085 | 0.130 | 0.107 | 0.035 |
| torch.compile | 0.185 | 0.145 | 6.532 | 14.590 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.569 | 1.185 | 3.487 | 0.591 |
| xarray with CuPy | 0.705 | — | 0.377 | — |
| xarray with NumPy | — | 5.416 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.816 | 1.169 | 0.678 | 0.454 |
| xarray with CuPy | 1.004 | — | 0.154 | — |
| xarray with NumPy | — | 7.840 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.270 | 1.059 | 0.494 | 0.271 |
| CuPy sparse | 0.733 | — | 10.312 | — |
| SciPy sparse | — | 7.040 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.290 | 0.471 | 0.560 | 0.323 |
| CuPy | 2.168 | — | 7.165 | — |
| Parakeet (Arrow batch to result) | 2.201 | 1.192 | 0.004 | 0.001 |
| NumPy | — | 0.635 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.405 | 5.844 | 4.025 | 0.735 |
| CuPy | 1.170 | — | 1.216 | — |
| NumPy | — | 3.883 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.731 | 0.396 | 2.388 | 0.849 |
| CuPy | 1.128 | — | 2.034 | — |
| NumPy | — | 2.162 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.400 | 0.386 | 0.801 | 0.594 |
| CuPy | 0.673 | — | 1.291 | — |
| NumPy | — | 0.680 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.260 | 0.425 | 1.339 | 0.474 |
| CuPy | 0.413 | — | 0.362 | — |
| NumPy | — | 0.437 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.400 | 0.734 | 1.041 | 0.812 |
| CuPy | 1.105 | — | 0.114 | — |
| NumPy | — | 1.241 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 0.163 | 1.119 | 0.549 |
| CuPy | 0.159 | — | 0.301 | — |
| NumPy | — | 0.513 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.349 | 0.029 | 0.245 | 0.279 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 13.031 | 7.693 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.673 | 4.832 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.40/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 0.367 | 0.649 | 0.394 |
| JAX ragged_dot | 0.242 | 2.747 | 3.535 | 0.070 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.211 | 0.258 | 0.153 |
| CuPy | 0.549 | — | 0.697 | — |
| NumPy | — | 1.404 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.253 | 0.198 | 0.230 | 0.121 |
| CuPy | 0.321 | — | 0.217 | — |
| NumPy | — | 0.705 | — | 0.001 |

<!-- end measurements -->
