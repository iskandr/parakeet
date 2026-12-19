# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.36 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.36) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.405 | 436.208 | 1.348 | 1.090 |
| Parakeet (comprehension) | 31.302 | 461.461 | 0.372 | 0.773 |
| Parakeet (par.* combinators) | 31.276 | 456.802 | 0.993 | 0.772 |
| Parakeet (par.map) | 31.336 | 448.339 | 0.459 | 0.818 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.497 | — | 0.218 | — |
| torch.compile | 18.744 | — | 8.972 | — |
| torch.compile (broadcast) | 75.247 | — | 6.848 | — |
| JAX jit | 130.744 | — | 0.473 | — |
| JAX jit (blocked GEMM) | 27.013 | 549.280 | 2.665 | 0.647 |
| Faiss (IndexFlatL2) | 18.087 | 234.460 | 0.082 | 0.444 |
| PyKeOps | 43.354 | 1,313.956 | 0.179 | 5.330 |
| Numba (parallel) | — | 1,900.364 | — | 3.020 |
| SciPy (cKDTree) | — | 4,581.090 | — | 4.624 |
| scikit-learn (brute) | — | 4,802.993 | — | 4.805 |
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
| Parakeet (NumPy style) · untiled | 8.877 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.636 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.538 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.708 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.328 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.713 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.369 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.778 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.905 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.094 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.602 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.981 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.518 | 848.456 | 2.801 | 1.723 |
| Parakeet (par.nn helpers) | 66.456 | 849.898 | 0.649 | 1.494 |
| Parakeet (comprehension) | 66.504 | 847.409 | 1.562 | 1.603 |
| Parakeet (par.* combinators) | 66.565 | 839.087 | 0.603 | 1.565 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.014 | — | 0.112 | — |
| torch.compile | 40.347 | — | 4.657 | — |
| torch.compile (broadcast) | 97.460 | — | 3.958 | — |
| JAX jit | 155.700 | — | 9.825 | — |
| JAX jit (blocked GEMM) | 55.587 | 1,975.584 | 2.410 | 2.410 |
| PyKeOps | 46.988 | 2,525.446 | 0.160 | 6.573 |
| Numba (parallel) | — | 2,809.188 | — | 3.978 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 22.044 | 417.288 | 4.773 | 1.072 |
| Parakeet (par.nn helpers) | 17.255 | 413.843 | 0.549 | 1.055 |
| Parakeet (par.* combinators) | 17.067 | 410.484 | 4.658 | 1.205 |
| CuPy | 129.516 | — | 5.734 | — |
| PyTorch SDPA | 12.776 | 31,406.517 | 0.021 | 33.950 |
| torch.compile | 12.795 | — | 0.137 | — |
| JAX jit | 26.425 | — | 4.462 | — |
| JAX jit (causal SDPA) | 26.452 | 3,105.968 | 0.681 | 2.675 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.415 | 7.699 | 0.541 | 0.266 |
| Parakeet (comprehension) | 13.396 | 7.700 | 0.365 | 0.252 |
| Parakeet (NumPy broadcast) | 13.459 | 7.797 | 0.350 | 0.261 |
| Parakeet (for loop) | 13.406 | 8.094 | 0.370 | 0.258 |
| CuPy | 26.395 | — | 1.050 | — |
| PyTorch (scatter_add) | 26.375 | 88.824 | 0.081 | 0.089 |
| torch.compile | 13.291 | — | 0.881 | — |
| JAX jit | 13.054 | — | 0.209 | — |
| JAX jit (segment sum) | 16.559 | 98.448 | 0.174 | 0.159 |
| Numba (parallel) | — | 7.204 | — | 1.393 |
| Numba (serial) | — | 54.256 | — | 0.579 |
| NumPy | — | 150.765 | — | 0.152 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.961 | Not run on this backend | 1.809 | — |
| Parakeet (BFS->DFS, CUDA) | 108.976 | Not run on this backend | 1.798 | — |
| XGBoost (CUDA hist, 1 tree) | 6.430 | — | 0.062 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.506 | — | 0.764 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 8.229 | — | 0.951 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.548 | — | 0.830 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.895 | — | 1.159 |
| scikit-learn (HistGB) | — | 164.677 | — | 0.198 |
| LightGBM (1 tree) | — | 3.905 | — | 0.702 |
| XGBoost (hist, 1 tree) | — | 2.181 | — | 0.349 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 64.052 | Not run on this backend | 0.066 | — |
| Parakeet (BFS->DFS, CUDA) | 64.089 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.337 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.415 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.644 | — | 0.005 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.472 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.663 | — | 0.005 |
| scikit-learn (HistGB) | — | 165.844 | — | 0.164 |
| LightGBM (1 tree) | — | 5.575 | — | 0.039 |
| XGBoost (hist, 1 tree) | — | 2.242 | — | 0.092 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.813 | 762.810 | 2.857 | 1.185 |
| Parakeet (par.nn helpers) | 38.788 | 765.074 | 0.275 | 1.178 |
| Parakeet (par.* combinators) | 38.941 | 763.567 | 0.731 | 1.302 |
| CuPy | 76.935 | — | 0.715 | — |
| PyTorch (cross_entropy) | 21.835 | 823.664 | 0.025 | 0.888 |
| torch.compile | 12.883 | — | 2.145 | — |
| JAX jit | 17.434 | — | 5.857 | — |
| JAX jit (blocked logsumexp) | 25.398 | 1,023.873 | 1.873 | 1.382 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.354 | 17.242 | 0.456 | 0.137 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.157 | 21.905 | 9.715 | 7.207 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.591 | 23.008 | 6.667 | 7.489 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.210 | Not run on this backend | 11.057 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.345 | Not run on this backend | 7.657 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.159 | 11.692 | 15.766 | 19.753 | 5.1e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.254 | — | 10.464 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.473 | — | 9.950 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.252 | 14.408 | 58.854 | 0.578 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.828 | — | 19.304 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 18.886 | 78.474 | 0.034 | 0.109 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.985 | 123.919 | 9.829 | 10.971 | 1.5e-07 | 1.8e-07 | 175 |
| Parakeet par.nn.Module FP32 | 12.539 | 134.481 | 7.531 | 11.273 | 1.5e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.686 | Not run on this backend | 7.884 | — | 7.8e-05 | — | 179 |
| Parakeet par.nn.Module TF32 | 6.023 | Not run on this backend | 5.706 | — | 7.8e-05 | — | 188 |
| torch.compile FP32 | 9.527 | 51.973 | 12.562 | 8.801 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.877 | — | 8.959 | — | 7.5e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.183 | — | 9.380 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.654 | 147.127 | 80.992 | 1.304 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.836 | — | 25.850 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.821 | 418.269 | 0.070 | 0.674 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 48.383 | 469.347 | 8.957 | 14.559 | 1.9e-07 | 1.4e-07 | 231 |
| Parakeet par.nn.Module FP32 | 49.739 | 472.520 | 9.514 | 16.183 | 2e-07 | 1.4e-07 | 243 |
| Parakeet NumPy functional TF32 | 15.741 | Not run on this backend | 5.535 | — | 8.2e-05 (4 outlier leaves) | — | 239 |
| Parakeet par.nn.Module TF32 | 19.437 | Not run on this backend | 5.454 | — | 8.2e-05 (6 outlier leaves) | — | 253 |
| torch.compile FP32 | 45.639 | 299.055 | 15.394 | 11.855 | 1.7e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.888 | — | 14.708 | — | 8.1e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.499 | — | 11.772 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.330 | 619.187 | 80.706 | 1.564 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 18.371 | — | 28.278 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.36/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 16.186 | 0.475 |
| Parakeet TF32 PTX | 5.435 | 21.960 |
| Parakeet TF32 NVRTC | 5.624 | 14.053 |
| Parakeet TF32 nvcc | 5.832 | 21.745 |
| torch.compile FP32 | 8.761 | 15.488 |
| torch.compile TF32 | 7.814 | 11.186 |
| torch.compile SDPA TF32 | 8.095 | 9.758 |
| JAX jit FP32 | 10.896 | 85.949 |
| JAX jit TF32 | 5.849 | 25.699 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 19.140 | 1,517.808 | 0.660 | 2.300 |
| Parakeet (2D comprehension) | 15.759 | 1,449.559 | 0.433 | 1.664 |
| PyTorch (CUDA eager) | 377.144 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.671 | — | 210.542 | — |
| JAX (CUDA jit) | 45.071 | — | 8.733 | — |
| Numba (parallel) | — | 1,216.652 | — | 2.041 |
| PyTorch (shifted stencil) | — | 15,501.498 | — | 14.994 |
| JAX (jit shifted stencil) | — | 3,886.278 | — | 3.693 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.094 | 448.285 | 2.788 | 1.323 |
| Parakeet (online parfor, O(N) mem) | 856.307 | 702.854 | 1.436 | 1.501 |
| PyTorch (CUDA eager) | 54.494 | — | 0.306 | — |
| PyTorch (CUDA torch.compile) | 17.457 | — | 27.266 | — |
| JAX (CUDA jit) | 14.391 | — | 5.172 | — |
| SciPy (cdist + logsumexp) | — | 24,931.227 | — | 25.148 |
| Numba (parallel online) | — | 1,186.208 | — | 2.468 |
| PyTorch (cdist + logsumexp) | — | 2,031.954 | — | 2.043 |
| JAX (jit + logsumexp) | — | 321.729 | — | 0.387 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.738 | 123.818 | 0.311 | 0.299 |
| Parakeet (NumPy vectorized) | 9.881 | 124.162 | 1.006 | 0.417 |
| PyTorch (CUDA eager) | 1,026.919 | — | 1.027 | — |
| JAX (CUDA jit) | 41.132 | — | 0.198 | — |
| NumPy (vectorized RK4) | — | 68,959.701 | — | 68.701 |
| Numba (parallel) | — | 732.583 | — | 1.170 |
| PyTorch (vectorized RK4) | — | 6,682.216 | — | 6.655 |
| JAX (jit + fori_loop) | — | 7,651.366 | — | 7.806 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 810.664 | 174.607 | 1.676 | 0.523 |
| Parakeet (par.value_and_grad) | 80.647 | 176.400 | 0.791 | 0.625 |
| Parakeet (closed-form grad) | 81.211 | 175.060 | 0.622 | 0.572 |
| PyTorch (CUDA autograd) | 42.114 | — | 0.109 | — |
| JAX (CUDA jit + value_and_grad) | 37.416 | — | 0.489 | — |
| NumPy (vectorized GD) | — | 577.980 | — | 0.566 |
| Numba (parallel) | — | 199.609 | — | 1.186 |
| PyTorch (autograd GD) | — | 371.528 | — | 0.373 |
| JAX (jit + value_and_grad) | — | 1,880.115 | — | 1.958 |
| scikit-learn (L-BFGS solver) | — | 233.016 | — | 0.236 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.370 | 7.619 | 0.357 | 0.441 |
| JAX (sorted segment sum) | 6.577 | — | 0.206 | — |
| Parakeet (comprehension) | Not run on this backend | 8.059 | — | 0.221 |
| Parakeet (loop, 1T) | Not run on this backend | 7.287 | — | 0.228 |
| SciPy (scipy.sparse CSR) | — | 55.290 | — | 0.059 |
| Numba (parallel) | — | 4.251 | — | 1.599 |
| PyTorch (sparse CSR mm) | — | 9.386 | — | 0.012 |
| JAX (jit segment_sum) | — | 127.634 | — | 0.238 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.683 | 2.219 | 0.588 | 0.176 |
| JAX (batched anti-diagonals) | 4.705 | — | 0.160 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.518 | — | 0.227 |
| Numba (parallel) | — | 1.704 | — | 0.687 |
| NumPy (anti-diagonal batched) | — | 524.759 | — | 0.531 |
| PyTorch (anti-diagonal batched) | — | 104.776 | — | 0.105 |
| JAX (vmap + lax.scan) | — | 93.118 | — | 0.343 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.185 | 0.588 | 0.750 | 0.243 |
| JAX (jit + lax.scan) | 3.691 | 40.184 | 0.163 | 0.181 |
| NumPy (batched vectorized) | — | 465.601 | — | 0.489 |
| Numba (parallel) | — | 1.571 | — | 1.011 |
| PyTorch (batched vectorized) | — | 38.035 | — | 0.037 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.203 | 6.550 | 0.478 | 2.183 |
| Parakeet (par.map) | 0.182 | Not run on this backend | 0.276 | — |
| Parakeet (comprehension) | 0.240 | 6.416 | 0.274 | 0.137 |
| PyTorch (torch.compile) | 0.190 | — | 4.083 | — |
| PyTorch (eager) | 0.755 | — | 0.053 | — |
| JAX (jit) | 0.303 | — | 0.205 | — |
| Parakeet (par operators) | Not run on this backend | 3.486 | — | 0.137 |
| Parakeet (loop, 1T) | Not run on this backend | 3.514 | — | 0.134 |
| NumPy (broadcast) | — | 134.251 | — | 0.163 |
| Numba (parallel) | — | 8.247 | — | 1.734 |
| Numba (1T) | — | 85.666 | — | 0.305 |
| PyTorch (CPU) | — | 424.767 | — | 0.416 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.184 | Not run on this backend | 0.238 | — |
| Parakeet (comprehension) | 0.183 | 3.646 | 0.275 | 0.129 |
| JAX (jit) | 4.428 | — | 0.094 | — |
| Parakeet (par operators) | Not run on this backend | 3.663 | — | 0.130 |
| Parakeet (loop, 1T) | Not run on this backend | 106.067 | — | 0.209 |
| NumPy (vectorized) | — | 1,483.724 | — | 1.502 |
| Numba (parallel) | — | 10.973 | — | 0.511 |
| Numba (1T) | — | 101.429 | — | 0.281 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.267 | Not run on this backend | 0.499 | — |
| Parakeet (NumPy) | 0.271 | 0.845 | 0.440 | 0.179 |
| Parakeet (comprehension) | 0.268 | 0.823 | 0.556 | 0.176 |
| PyTorch (torch.compile) | 0.568 | — | 1.166 | — |
| JAX (jit) | 0.454 | — | 2.078 | — |
| Parakeet (par operators) | Not run on this backend | 0.419 | — | 0.539 |
| Parakeet (loop, 1T) | Not run on this backend | 18.450 | — | 0.257 |
| NumPy (broadcast) | — | 864.533 | — | 0.872 |
| Numba (parallel) | — | 5.989 | — | 0.452 |
| PyTorch (broadcast) | — | 193.296 | — | 0.173 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.403 | 3.836 | 0.397 | 0.246 |
| Parakeet (par.parfor) | 0.394 | Not run on this backend | 0.353 | — |
| Parakeet (comprehension) | 0.386 | 3.885 | 0.368 | 0.380 |
| PyTorch (torch.compile) | 0.347 | — | 3.795 | — |
| JAX (jit) | 2.128 | — | 0.083 | — |
| Parakeet (par operators) | Not run on this backend | 3.874 | — | 0.399 |
| Parakeet (loop, 1T) | Not run on this backend | 6.367 | — | 0.382 |
| NumPy (slicing) | — | 40.498 | — | 0.044 |
| Numba (parallel) | — | 119.996 | — | 0.746 |
| PyTorch (conv2d) | — | 209.850 | — | 0.288 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.666 | Not run on this backend | 0.359 | — |
| JAX (associative_scan) | 1.150 | — | 1.049 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.636 | — | 0.183 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.855 | — | 0.151 |
| Parakeet (1T) | Not run on this backend | 28.497 | — | 0.162 |
| SciPy (lfilter) | — | 112.000 | — | 0.112 |
| Numba (1T) | — | 37.639 | — | 0.157 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.621 | 13.128 | 1.100 | 0.480 |
| Parakeet (comprehension) | 1.616 | 13.674 | 0.906 | 0.477 |
| PyTorch (torch.compile) | 0.774 | — | 2.035 | — |
| JAX (jit) | 0.914 | — | 0.477 | — |
| Parakeet (loop, 1T) | Not run on this backend | 83.791 | — | 0.338 |
| NumPy (matmul + add.at) | — | 139.232 | — | 0.145 |
| Numba (parallel) | — | 10.646 | — | 2.416 |
| PyTorch (cdist + scatter) | — | 178.533 | — | 0.138 |
| scikit-learn (KMeans, 1 iter) | — | 33.551 | — | 0.057 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.662 | Not run on this backend | 0.535 | — |
| Parakeet (Biotite sequences to score) | 11.635 | 7.573 | 0.732 | 0.383 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.481 | — | 0.278 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.966 | — | 0.738 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.131 | — | 0.591 |
| Biopython (C PairwiseAligner) | — | 13.274 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.641 | — | 0.023 |
| parasail (C SIMD) | — | 9.527 | — | 0.010 |
| Numba (parallel) | — | 0.337 | — | 1.231 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.568 | Not run on this backend | 0.675 | — |
| Parakeet (list[str] to result) | 2.521 | 1.067 | 0.658 | 0.230 |
| Parakeet (pandas Arrow strings to result) | 2.181 | 0.689 | 0.380 | 0.222 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.309 | — | 0.473 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.655 | — | 0.179 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.769 | — | 0.172 |
| edlib (C++ Myers) | — | 6.265 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.803 | — | 0.005 |
| Numba (parallel) | — | 0.143 | — | 1.914 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.203 | Not run on this backend | 1.093 | — |
| PyTorch (torch.compile float32) | 0.857 | — | 3.197 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.443 | — | 0.939 |
| Parakeet (tiled, 1T) | Not run on this backend | 33.018 | — | 0.323 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.946 | — | 0.177 |
| RDKit (C++ BulkTanimoto) | — | 292.311 | — | 0.294 |
| Numba (parallel) | — | 1.408 | — | 0.712 |
| SciPy (cdist jaccard) | — | 7,806.478 | — | 7.830 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.596 | Not run on this backend | 5.466 | — |
| Parakeet (comprehension) | 0.642 | Not run on this backend | 5.240 | — |
| Parakeet (Biotite atoms to result) | 2.280 | Not run on this backend | 5.210 | — |
| PyTorch (batched SVD) | 2.087 | 6.603 | 0.917 | 0.010 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.466 | — | 2.843 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.456 | — | 2.519 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.132 | — | 1.762 |
| NumPy (batched SVD) | — | 26.242 | — | 0.027 |
| Biotite (batched f32) | — | 25.863 | — | 0.027 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.293 | — | 2.640 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.431 | Not run on this backend | 0.307 | — |
| PyTorch (scatter_add) | 0.955 | — | 0.024 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 5.679 | — | 0.222 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.081 | — | 0.180 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.654 | — | 0.167 |
| NumPy (6× bincount) | — | 56.562 | — | 0.061 |
| Numba (1T) | — | 22.172 | — | 0.450 |
| Numba (parallel) | — | 13.671 | — | 1.832 |
| PyTorch (scatter) | — | 21.547 | — | 0.019 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.133 | 1.103 | 0.525 | 0.274 |
| Parakeet (par.parfor) | 0.126 | 0.836 | 0.725 | 0.218 |
| Parakeet (NumPy) | 0.309 | 1.690 | 1.681 | 0.862 |
| Parakeet (Biotite atoms to result) | 2.752 | Not run on this backend | 2.298 | — |
| PyTorch (torch.compile) | 0.158 | — | 2.016 | — |
| JAX (jit) | 0.185 | — | 0.425 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.266 | — | 0.213 |
| NumPy (broadcast) | — | 41.968 | — | 0.051 |
| Biotite (dihedral) | — | 41.964 | — | 0.041 |
| Numba (parallel) | — | 0.360 | — | 0.840 |
| PyTorch (vectorized) | — | 8.272 | — | 0.010 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.249 | — | 1.464 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.917 | Not run on this backend | 0.583 | — |
| Parakeet (filter_pairs) | 1.888 | Not run on this backend | 0.615 | — |
| Parakeet (Biotite atoms to result) | 4.143 | 2.389 | 0.504 | 0.274 |
| PyTorch (cdist + nonzero) | 1.068 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.830 | — | 0.791 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.161 | — | 0.235 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.904 | — | 0.215 |
| Parakeet (loop, 1T) | Not run on this backend | 18.355 | — | 0.211 |
| SciPy (cKDTree.query_pairs) | — | 5.397 | — | 0.006 |
| Biotite (CellList) | — | 7.179 | — | 0.016 |
| Numba (parallel O(N^2)) | — | 4.237 | — | 1.005 |
| SciPy (cdist full matrix) | — | 112.123 | — | 0.120 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 169.785 | 76.993 | 0.978 | 0.468 |
| Parakeet (FASTQ text pairs to result) | 230.458 | 115.516 | 0.929 | 0.472 |
| Parakeet (read comprehension) | Not run on this backend | 81.160 | — | 0.563 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 455.580 | — | 0.860 |
| Numba (parallel rolling) | — | 595.640 | — | 3.550 |
| Biotite (KmerAlphabet) | — | 4,679.023 | — | 4.728 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.437 | Not run on this backend | 1.051 | — |
| Parakeet (list[str] to result) | 8.700 | 1.989 | 0.307 | 0.144 |
| Parakeet (packed, multicore) | Not run on this backend | 0.582 | — | 0.487 |
| Parakeet (packed, 1T) | Not run on this backend | 10.202 | — | 0.405 |
| Numba (same unitig scoring, parallel) | — | 0.261 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.017 | Not run on this backend | 1.117 | — |
| Parakeet (list[str] to abundance) | 56.444 | 39.901 | 1.160 | 0.745 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 7.542 | — | 0.687 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 124.460 | — | 0.664 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 83.422 | — | 0.610 |
| Numba (parallel EC + EM) | — | 10.367 | — | 3.892 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.032 | 1.899 | 2.736 | 1.157 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.797 | — | 1.479 |
| Parakeet (1T) | Not run on this backend | 22.368 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.935 | — | 10.484 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,879.884 | — | 1.877 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.667 | 1.113 | 1.414 | 0.587 |
| Parakeet (pandas, dense keys) | 2.730 | 1.130 | 0.741 | 0.474 |
| Parakeet (SeriesGroupBy .agg) | 2.758 | 1.183 | 0.555 | 0.380 |
| Parakeet (pandas, dynamic keys) | 4.543 | 1.881 | 1.359 | 0.643 |
| Parakeet (direct pd.DataFrame) | 5.188 | 2.238 | 0.875 | 0.553 |
| pandas (eager) | — | 16.022 | — | 0.024 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.225 | 2.265 | 1.808 | 0.920 |
| Parakeet (direct pd.DataFrame) | 7.001 | 2.693 | 1.351 | 0.920 |
| pandas (eager) | — | 26.372 | — | 0.028 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.180 | 1.470 | 1.184 | 0.594 |
| Parakeet (direct pd.DataFrame) | 11.021 | 2.857 | 1.098 | 0.595 |
| pandas (eager) | — | 8.477 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.708 | 1.222 | 0.512 | 0.165 |
| Parakeet (direct pd.DataFrame) | 3.572 | 1.852 | 0.443 | 0.164 |
| pandas (eager) | — | 4.910 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.579 | 1.792 | 1.297 | 0.500 |
| Parakeet (direct pd.Series) | 4.816 | 1.903 | 0.697 | 0.446 |
| pandas (eager) | — | 21.902 | — | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.502 | 4.226 | 0.892 | 0.267 |
| Parakeet (direct pd.Series) | 8.649 | 4.367 | 0.451 | 0.271 |
| pandas (eager) | — | 33.396 | — | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.644 | 0.710 | 0.379 | 0.198 |
| Parakeet (direct pd.Series Arrow) | 2.916 | 0.912 | 0.249 | 0.200 |
| pandas (eager, object str) | — | 17.995 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.400 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.531 | 4.421 | 0.547 | 0.303 |
| Parakeet (direct pd.Series Float64) | 11.226 | 4.875 | 0.577 | 0.302 |
| pandas (eager) | — | 22.571 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.303 | 1.096 | 0.342 | 0.209 |
| Parakeet (direct pd.DataFrame) | 3.223 | 1.530 | 0.236 | 0.209 |
| pandas (eager) | — | 18.909 | — | 0.024 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.803 | 0.160 | 0.231 | 0.135 |
| Python class + NumPy (eager) | — | 3.094 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.107 | 1.838 | 0.203 | 0.110 |
| Parakeet (Alphabet LUT) | 3.194 | 0.546 | 0.192 | 0.108 |
| Parakeet (loop) | 2.647 | Not run on this backend | 0.203 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.195 | — | 0.146 |
| NumPy (broadcast) | — | 6.766 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.086 | 0.297 | 1.643 | 0.909 |
| pandas (eager) | — | 0.365 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.963 | 0.482 | 0.272 | 0.157 |
| pandas (eager) | — | 1.298 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.217 | 0.881 | 0.325 | 0.155 |
| pandas (eager) | — | 5.394 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.425 | 0.665 | 0.534 | 0.381 |
| pandas (eager) | — | 3.172 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.288 | 0.554 |
| Parakeet (comprehension) | 0.243 | 0.320 |
| Parakeet (par.* combinators) | 0.275 | 0.322 |
| Parakeet (par.map) | 0.193 | 0.325 |
| Parakeet (for loop) | 0.260 | 0.328 |
| Numba (parallel) | 0.090 | 0.942 |
| Faiss (IndexFlatL2) | 0.054 | 0.001 |
| SciPy (cKDTree) | 2.415 | 0.004 |
| scikit-learn (brute) | 4.266 | 0.011 |
| PyKeOps | 0.069 | 4.063 |
| PyTorch (cdist) | 84.499 | 0.078 |
| NumPy | 7.312 | 0.010 |
| JAX jit (blocked GEMM) | 1.342 | 0.108 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.072 | 0.887 |
| Parakeet (par.nn helpers) | 1.063 | 0.650 |
| Parakeet (comprehension) | 1.052 | 0.757 |
| Parakeet (par.* combinators) | 0.979 | 0.726 |
| Parakeet (for loop) | 0.601 | 0.214 |
| Numba (parallel) | 6.005 | 1.183 |
| PyKeOps | 5.996 | 4.039 |
| SciPy (cdist) | 1.294 | 0.004 |
| PyTorch (cdist) | 89.991 | 0.120 |
| NumPy | 7.835 | 0.008 |
| JAX jit (blocked GEMM) | 0.590 | 0.055 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.074 | 0.033 |
| Parakeet (comprehension) | 0.918 | 0.002 |
| Parakeet (par.* combinators) | 1.072 | 0.002 |
| Parakeet (par.map) | 0.908 | 0.002 |
| Parakeet (for loop) | 0.983 | 0.003 |
| Numba (parallel) | 10.499 | 0.008 |
| Faiss (IndexFlatL2) | 0.661 | 0.011 |
| SciPy (cKDTree) | 10.143 | 0.012 |
| scikit-learn (brute) | 102.947 | 0.120 |
| PyKeOps | 7.052 | 0.007 |
| PyTorch (cdist) | 96.337 | 0.067 |
| NumPy | 318.396 | 0.316 |
| JAX jit (blocked GEMM) | 3.461 | 0.066 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.309 | 0.004 |
| Parakeet (par.nn helpers) | 3.204 | 0.004 |
| Parakeet (comprehension) | 3.269 | 0.004 |
| Parakeet (par.* combinators) | 3.252 | 0.004 |
| Parakeet (for loop) | 3.575 | 0.005 |
| Numba (parallel) | 11.350 | 0.011 |
| PyKeOps | 4.604 | 0.006 |
| SciPy (cdist) | 76.968 | 0.079 |
| PyTorch (cdist) | 101.138 | 0.156 |
| NumPy | 343.569 | 0.347 |
| JAX jit (blocked GEMM) | 5.985 | 0.115 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.384 | 0.623 |
| Parakeet (par.nn helpers) | 1.333 | 0.625 |
| Parakeet (par.* combinators) | 1.469 | 0.772 |
| PyTorch SDPA | 163.518 | 0.439 |
| NumPy | 6.242 | 0.056 |
| JAX jit (causal SDPA) | 1.020 | 0.105 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.671 | 0.414 |
| Parakeet (par.nn helpers) | 1.618 | 0.411 |
| Parakeet (par.* combinators) | 1.693 | 0.537 |
| PyTorch (cross_entropy) | 11.995 | 0.013 |
| NumPy | 8.390 | 0.019 |
| JAX jit (blocked logsumexp) | 2.268 | 0.129 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.474 | 0.259 |
| Parakeet (comprehension) | 0.478 | 0.245 |
| Parakeet (NumPy broadcast) | 0.464 | 0.257 |
| Parakeet (for loop) | 0.467 | 0.249 |
| Numba (parallel) | 17.998 | 1.593 |
| Numba (serial) | 0.294 | 0.322 |
| PyTorch (scatter_add) | 0.520 | 0.001 |
| NumPy | 0.744 | 0.001 |
| JAX jit (segment sum) | 0.564 | 0.064 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.36 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/9bd847ec/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`9bd847ec27a9`](https://github.com/iskandr/parakeet/commit/9bd847ec27a9462e399bed0a6f3fcde62ae135b6).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.36/benchmarks)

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
| Parakeet (planned) | 0.154 | 0.870 | 0.885 | 0.386 |
| Parakeet (source order) | 0.144 | 0.470 | 0.379 | 0.165 |
| JAX jit (factored) | 0.240 | 0.479 | 0.192 | 0.134 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.123 | 0.350 | 0.642 | 0.135 |
| Parakeet (source order) | 0.893 | 0.265 | 0.491 | 0.121 |
| JAX jit (factored) | 0.171 | 0.079 | 0.160 | 0.040 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.128 | 0.470 | 0.649 | 0.153 |
| Parakeet (source order) | 0.967 | 0.437 | 0.529 | 0.146 |
| JAX jit (factored) | 0.173 | 0.277 | 0.155 | 0.052 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.235 | 0.568 | 1.231 | 0.173 |
| Parakeet (separate projections) | 0.230 | 0.745 | 1.815 | 0.171 |
| JAX jit (factored) | 0.327 | 1.749 | 5.556 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.128 | Not run on this backend | 0.377 | — |
| Parakeet (NVRTC) | 0.125 | Not run on this backend | 0.111 | — |
| JAX jit | 0.237 | 0.212 | 0.100 | 0.013 |
| Parakeet (CPU) | Not run on this backend | 0.274 | — | 0.258 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.471 | 2.119 | 0.918 | 0.567 |
| JAX jit (sorted segment reductions) | 0.478 | 6.270 | 0.317 | 0.214 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.626 | 1.852 | 0.387 | 0.297 |
| JAX jit (rolling hyperplane JVP) | 3.016 | 4.691 | 0.156 | 0.204 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.640 | 1.676 | 0.603 | 0.551 |
| JAX jit (rolling hyperplanes) | 3.156 | 1.689 | 0.162 | 0.151 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.038 | 0.348 | 0.579 | 0.419 |
| Parakeet (Arrow input) | 1.733 | 0.697 | 0.441 | 0.258 |
| pandas Categorical | — | 0.080 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.124 | 0.188 | 0.208 | 0.104 |
| JAX jit (static dictionary) | 0.101 | 0.092 | 0.205 | 0.130 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.210 | 0.556 | 0.422 | 0.334 |
| JAX jit (packed gather) | 0.123 | 0.242 | 0.098 | 0.056 |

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
| Parakeet | 0.501 | 1.324 | 2.530 | 0.324 |
| PyTorch matmul | 0.044 | 41.823 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.485 | 0.617 | 1.795 | 0.587 |
| PyTorch matmul | 0.071 | 9.907 | 0.000 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.506 | 1.432 | 2.442 | 0.239 |
| PyTorch matmul | 0.037 | 0.158 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.511 | 0.440 | 1.617 | 0.434 |
| PyTorch matmul | 0.073 | 0.155 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.716 | 1.242 | 0.006 | 0.363 |
| PyTorch eager | 0.488 | 1.075 | 0.001 | 0.001 |
| torch.compile | 0.561 | 0.371 | 1.480 | 1.754 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.296 | 17.404 | 8.880 | 5.106 |
| PyTorch eager | 6.358 | 10.133 | 0.007 | 0.013 |
| torch.compile | 2.973 | 4.587 | 11.086 | 5.117 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.529 | 0.694 | 3.459 | 0.829 |
| PyTorch eager | 0.079 | 23.996 | 0.103 | 0.030 |
| torch.compile | 0.184 | 0.144 | 6.318 | 13.882 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.572 | 1.210 | 3.454 | 0.597 |
| xarray with CuPy | 0.689 | — | 0.379 | — |
| xarray with NumPy | — | 5.084 | — | 0.008 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.818 | 1.187 | 0.690 | 0.451 |
| xarray with CuPy | 1.009 | — | 0.163 | — |
| xarray with NumPy | — | 7.620 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.264 | 0.992 | 0.489 | 0.268 |
| CuPy sparse | 0.721 | — | 10.263 | — |
| SciPy sparse | — | 7.112 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.310 | 0.506 | 0.555 | 0.318 |
| CuPy | 2.200 | — | 7.224 | — |
| Parakeet (Arrow batch to result) | 2.234 | 1.180 | 0.003 | 0.001 |
| NumPy | — | 0.627 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.439 | 5.241 | 4.049 | 0.732 |
| CuPy | 1.184 | — | 1.227 | — |
| NumPy | — | 3.557 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.665 | 0.388 | 2.303 | 0.841 |
| CuPy | 1.094 | — | 1.941 | — |
| NumPy | — | 3.443 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.392 | 0.407 | 0.774 | 0.597 |
| CuPy | 0.656 | — | 1.254 | — |
| NumPy | — | 0.675 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.255 | 0.404 | 1.301 | 0.484 |
| CuPy | 0.416 | — | 0.350 | — |
| NumPy | — | 0.436 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.419 | 0.793 | 1.009 | 0.815 |
| CuPy | 1.120 | — | 0.114 | — |
| NumPy | — | 1.337 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.261 | 0.158 | 1.105 | 0.280 |
| CuPy | 0.154 | — | 0.293 | — |
| NumPy | — | 0.440 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.346 | 0.035 | 0.240 | 0.117 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.557 | 7.703 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.598 | 4.887 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.241 | 0.338 | 0.609 | 0.378 |
| JAX ragged_dot | 0.245 | 3.159 | 3.697 | 0.066 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.215 | 0.193 | 0.250 | 0.152 |
| CuPy | 0.556 | — | 0.676 | — |
| NumPy | — | 1.429 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.208 | 0.190 | 0.223 | 0.120 |
| CuPy | 0.322 | — | 0.207 | — |
| NumPy | — | 0.703 | — | 0.001 |

<!-- end measurements -->
