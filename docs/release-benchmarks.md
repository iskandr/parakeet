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
| Parakeet (NumPy broadcast) | 31.325 | 454.258 | 1.397 | 1.056 |
| Parakeet (comprehension) | 31.343 | 479.211 | 0.528 | 0.791 |
| Parakeet (par.* combinators) | 31.313 | 474.893 | 1.192 | 0.776 |
| Parakeet (par.map) | 31.343 | 480.032 | 0.621 | 0.827 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.360 | — | 0.208 | — |
| torch.compile | 18.800 | — | 8.973 | — |
| torch.compile (broadcast) | 75.230 | — | 6.887 | — |
| JAX jit | 130.322 | — | 0.510 | — |
| JAX jit (blocked GEMM) | 26.239 | 520.681 | 2.660 | 0.592 |
| Faiss (IndexFlatL2) | 17.716 | 250.230 | 0.086 | 0.378 |
| PyKeOps | 43.060 | 1,322.536 | 0.179 | 5.206 |
| Numba (parallel) | — | 1,904.377 | — | 3.077 |
| SciPy (cKDTree) | — | 3,920.506 | — | 4.266 |
| scikit-learn (brute) | — | 4,105.771 | — | 4.078 |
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
| Parakeet (NumPy style) · untiled | 7.612 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.671 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.647 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.759 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.473 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.752 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.543 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.851 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.297 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.120 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.041 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.993 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.615 | 851.724 | 2.777 | 1.709 |
| Parakeet (par.nn helpers) | 66.651 | 852.442 | 0.646 | 1.480 |
| Parakeet (comprehension) | 66.660 | 849.384 | 1.516 | 1.579 |
| Parakeet (par.* combinators) | 66.636 | 840.581 | 0.690 | 1.551 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.008 | — | 0.112 | — |
| torch.compile | 40.450 | — | 4.768 | — |
| torch.compile (broadcast) | 97.215 | — | 4.032 | — |
| JAX jit | 155.367 | — | 10.035 | — |
| JAX jit (blocked GEMM) | 55.779 | 2,685.245 | 2.392 | 2.736 |
| PyKeOps | 46.864 | 2,536.085 | 0.160 | 6.404 |
| Numba (parallel) | — | 2,830.710 | — | 3.971 |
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
| Parakeet (NumPy broadcast) | 22.061 | 414.744 | 4.809 | 1.053 |
| Parakeet (par.nn helpers) | 17.261 | 409.261 | 0.556 | 1.035 |
| Parakeet (par.* combinators) | 17.107 | 409.476 | 4.623 | 1.172 |
| CuPy | 129.073 | — | 5.831 | — |
| PyTorch SDPA | 12.770 | 25,645.289 | 0.021 | 27.301 |
| torch.compile | 12.934 | — | 0.143 | — |
| JAX jit | 26.612 | — | 4.531 | — |
| JAX jit (causal SDPA) | 26.628 | 2,837.540 | 0.719 | 2.428 |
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
| Parakeet (par.* combinators) | 13.587 | 5.249 | 0.565 | 0.256 |
| Parakeet (comprehension) | 13.564 | 4.765 | 0.375 | 0.246 |
| Parakeet (NumPy broadcast) | 13.469 | 5.682 | 0.337 | 0.251 |
| Parakeet (for loop) | 13.572 | 4.996 | 0.380 | 0.245 |
| CuPy | 26.474 | — | 1.088 | — |
| PyTorch (scatter_add) | 26.648 | 85.984 | 0.082 | 0.086 |
| torch.compile | 13.391 | — | 0.898 | — |
| JAX jit | 16.893 | — | 0.202 | — |
| JAX jit (segment sum) | 16.775 | 90.925 | 0.176 | 0.137 |
| Numba (parallel) | — | 8.230 | — | 1.300 |
| Numba (serial) | — | 52.988 | — | 0.533 |
| NumPy | — | 143.545 | — | 0.145 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.600 | Not run on this backend | 1.822 | — |
| Parakeet (BFS->DFS, CUDA) | 109.958 | Not run on this backend | 1.807 | — |
| XGBoost (CUDA hist, 1 tree) | 6.725 | — | 0.062 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.887 | — | 0.729 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.090 | — | 0.926 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.816 | — | 0.811 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.856 | — | 1.131 |
| scikit-learn (HistGB) | — | 163.005 | — | 0.196 |
| LightGBM (1 tree) | — | 3.263 | — | 0.693 |
| XGBoost (hist, 1 tree) | — | 2.149 | — | 0.344 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 64.581 | Not run on this backend | 0.066 | — |
| Parakeet (BFS->DFS, CUDA) | 64.742 | Not run on this backend | 0.067 | — |
| XGBoost (CUDA hist, 1 tree) | 6.799 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.360 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.236 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.574 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.242 | — | 0.004 |
| scikit-learn (HistGB) | — | 162.996 | — | 0.162 |
| LightGBM (1 tree) | — | 4.954 | — | 0.020 |
| XGBoost (hist, 1 tree) | — | 1.920 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.987 | 773.684 | 2.990 | 1.163 |
| Parakeet (par.nn helpers) | 38.949 | 773.894 | 0.280 | 1.164 |
| Parakeet (par.* combinators) | 39.052 | 760.989 | 0.738 | 1.283 |
| CuPy | 76.663 | — | 0.735 | — |
| PyTorch (cross_entropy) | 22.002 | 831.962 | 0.025 | 1.115 |
| torch.compile | 12.798 | — | 2.196 | — |
| JAX jit | 17.229 | — | 5.779 | — |
| JAX jit (blocked logsumexp) | 25.655 | 948.347 | 2.358 | 1.035 |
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
| PyTorch eager FP32 | 8.884 | 16.232 | 0.456 | 0.122 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.227 | 19.323 | 9.960 | 6.899 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.661 | 21.841 | 6.663 | 7.175 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.296 | Not run on this backend | 10.662 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.355 | Not run on this backend | 7.580 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.222 | 9.397 | 16.071 | 19.357 | 6.2e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.419 | — | 5.514 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 4.548 | — | 9.831 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.376 | 14.676 | 58.138 | 0.585 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.783 | — | 19.243 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 19.745 | 80.911 | 0.036 | 0.097 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 10.673 | 104.446 | 9.802 | 10.587 | 1.6e-07 | 1.8e-07 | 175 |
| Parakeet par.nn.Module FP32 | 11.487 | 115.470 | 7.566 | 10.837 | 1.6e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.691 | Not run on this backend | 7.724 | — | 7.8e-05 | — | 179 |
| Parakeet par.nn.Module TF32 | 6.002 | Not run on this backend | 5.748 | — | 7.8e-05 | — | 188 |
| torch.compile FP32 | 8.688 | 55.664 | 12.652 | 8.535 | 1.7e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.109 | — | 9.158 | — | 7.6e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.276 | — | 9.562 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.892 | 124.854 | 81.507 | 1.225 | 1.7e-07 | 1.8e-07 | — |
| JAX jit TF32 | 6.030 | — | 25.893 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 55.051 | 483.972 | 0.070 | 0.596 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 48.900 | 443.955 | 9.007 | 14.082 | 1.8e-07 | 1.4e-07 | 255 |
| Parakeet par.nn.Module FP32 | 49.282 | 461.876 | 8.948 | 15.529 | 1.8e-07 | 1.4e-07 | 267 |
| Parakeet NumPy functional TF32 | 16.212 | Not run on this backend | 5.544 | — | 8.2e-05 (4 outlier leaves) | — | 239 |
| Parakeet par.nn.Module TF32 | 18.379 | Not run on this backend | 5.512 | — | 8.2e-05 (6 outlier leaves) | — | 253 |
| torch.compile FP32 | 45.714 | 299.756 | 15.758 | 11.396 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.076 | — | 15.037 | — | 8.1e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.401 | — | 11.899 | — | 8e-05 (3 outlier leaves) | — | — |
| JAX jit FP32 | 45.878 | 562.181 | 81.514 | 1.448 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 18.531 | — | 28.148 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.36/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 16.556 | 0.478 |
| Parakeet TF32 PTX | 5.386 | 22.011 |
| Parakeet TF32 NVRTC | 5.718 | 14.598 |
| Parakeet TF32 nvcc | 5.820 | 20.404 |
| torch.compile FP32 | 8.734 | 15.198 |
| torch.compile TF32 | 7.403 | 10.103 |
| torch.compile SDPA TF32 | 7.397 | 9.428 |
| JAX jit FP32 | 12.494 | 82.341 |
| JAX jit TF32 | 6.385 | 26.431 |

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
| Parakeet (par.parfor) | 16.629 | 1,531.284 | 0.682 | 2.320 |
| Parakeet (2D comprehension) | 15.832 | 1,474.507 | 0.448 | 1.686 |
| PyTorch (CUDA eager) | 377.214 | — | 0.425 | — |
| PyTorch (CUDA torch.compile) | 17.700 | — | 201.701 | — |
| JAX (CUDA jit) | 43.643 | — | 8.460 | — |
| Numba (parallel) | — | 1,237.173 | — | 2.075 |
| PyTorch (shifted stencil) | — | 15,868.578 | — | 15.119 |
| JAX (jit shifted stencil) | — | 3,898.832 | — | 3.754 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.296 | 451.640 | 2.805 | 1.339 |
| Parakeet (online parfor, O(N) mem) | 847.382 | 703.527 | 1.476 | 1.503 |
| PyTorch (CUDA eager) | 54.684 | — | 0.311 | — |
| PyTorch (CUDA torch.compile) | 17.256 | — | 27.144 | — |
| JAX (CUDA jit) | 14.470 | — | 5.290 | — |
| SciPy (cdist + logsumexp) | — | 25,601.883 | — | 25.526 |
| Numba (parallel online) | — | 1,188.053 | — | 2.488 |
| PyTorch (cdist + logsumexp) | — | 2,092.681 | — | 2.136 |
| JAX (jit + logsumexp) | — | 329.164 | — | 0.396 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.822 | 121.880 | 0.306 | 0.298 |
| Parakeet (NumPy vectorized) | 9.938 | 123.651 | 1.048 | 0.416 |
| PyTorch (CUDA eager) | 1,028.111 | — | 1.031 | — |
| JAX (CUDA jit) | 41.306 | — | 0.210 | — |
| NumPy (vectorized RK4) | — | 71,769.392 | — | 71.735 |
| Numba (parallel) | — | 732.100 | — | 1.171 |
| PyTorch (vectorized RK4) | — | 7,060.928 | — | 6.973 |
| JAX (jit + fori_loop) | — | 8,047.574 | — | 7.917 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 803.705 | 195.558 | 1.698 | 0.533 |
| Parakeet (par.value_and_grad) | 80.934 | 182.381 | 0.808 | 0.633 |
| Parakeet (closed-form grad) | 81.378 | 180.616 | 0.644 | 0.578 |
| PyTorch (CUDA autograd) | 42.108 | — | 0.112 | — |
| JAX (CUDA jit + value_and_grad) | 37.610 | — | 0.485 | — |
| NumPy (vectorized GD) | — | 558.275 | — | 0.576 |
| Numba (parallel) | — | 206.072 | — | 1.212 |
| PyTorch (autograd GD) | — | 381.233 | — | 0.381 |
| JAX (jit + value_and_grad) | — | 1,901.462 | — | 1.991 |
| scikit-learn (L-BFGS solver) | — | 246.658 | — | 0.232 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.380 | 7.493 | 0.365 | 0.444 |
| JAX (sorted segment sum) | 6.609 | — | 0.213 | — |
| Parakeet (comprehension) | Not run on this backend | 8.065 | — | 0.216 |
| Parakeet (loop, 1T) | Not run on this backend | 7.670 | — | 0.227 |
| SciPy (scipy.sparse CSR) | — | 56.248 | — | 0.061 |
| Numba (parallel) | — | 4.212 | — | 1.621 |
| PyTorch (sparse CSR mm) | — | 9.191 | — | 0.013 |
| JAX (jit segment_sum) | — | 137.557 | — | 0.242 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.692 | 1.858 | 0.604 | 0.177 |
| JAX (batched anti-diagonals) | 4.714 | — | 0.172 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.671 | — | 0.227 |
| Numba (parallel) | — | 1.688 | — | 0.693 |
| NumPy (anti-diagonal batched) | — | 525.414 | — | 0.529 |
| PyTorch (anti-diagonal batched) | — | 105.672 | — | 0.106 |
| JAX (vmap + lax.scan) | — | 88.929 | — | 0.343 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.186 | 0.604 | 0.764 | 0.245 |
| JAX (jit + lax.scan) | 3.652 | 41.006 | 0.179 | 0.182 |
| NumPy (batched vectorized) | — | 478.497 | — | 0.487 |
| Numba (parallel) | — | 1.580 | — | 1.011 |
| PyTorch (batched vectorized) | — | 37.704 | — | 0.037 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.189 | 6.344 | 0.468 | 2.183 |
| Parakeet (par.map) | 0.182 | Not run on this backend | 0.272 | — |
| Parakeet (comprehension) | 0.181 | 3.641 | 0.266 | 0.130 |
| PyTorch (torch.compile) | 0.187 | — | 4.075 | — |
| PyTorch (eager) | 0.763 | — | 0.054 | — |
| JAX (jit) | 0.269 | — | 0.208 | — |
| Parakeet (par operators) | Not run on this backend | 3.526 | — | 0.132 |
| Parakeet (loop, 1T) | Not run on this backend | 3.584 | — | 0.132 |
| NumPy (broadcast) | — | 119.899 | — | 0.145 |
| Numba (parallel) | — | 6.983 | — | 1.647 |
| Numba (1T) | — | 85.841 | — | 0.299 |
| PyTorch (CPU) | — | 356.069 | — | 0.350 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.179 | Not run on this backend | 0.238 | — |
| Parakeet (comprehension) | 0.187 | 3.625 | 0.277 | 0.126 |
| JAX (jit) | 4.411 | — | 0.093 | — |
| Parakeet (par operators) | Not run on this backend | 3.643 | — | 0.124 |
| Parakeet (loop, 1T) | Not run on this backend | 106.152 | — | 0.204 |
| NumPy (vectorized) | — | 1,336.031 | — | 1.375 |
| Numba (parallel) | — | 7.643 | — | 0.481 |
| Numba (1T) | — | 101.250 | — | 0.270 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.269 | Not run on this backend | 0.503 | — |
| Parakeet (NumPy) | 0.266 | 0.790 | 0.441 | 0.158 |
| Parakeet (comprehension) | 0.264 | 0.866 | 0.559 | 0.165 |
| PyTorch (torch.compile) | 0.569 | — | 1.184 | — |
| JAX (jit) | 0.464 | — | 2.134 | — |
| Parakeet (par operators) | Not run on this backend | 0.426 | — | 0.255 |
| Parakeet (loop, 1T) | Not run on this backend | 19.400 | — | 0.235 |
| NumPy (broadcast) | — | 856.758 | — | 0.858 |
| Numba (parallel) | — | 6.000 | — | 0.423 |
| PyTorch (broadcast) | — | 161.942 | — | 0.171 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.401 | 2.676 | 0.400 | 0.228 |
| Parakeet (par.parfor) | 0.372 | Not run on this backend | 0.352 | — |
| Parakeet (comprehension) | 0.383 | 2.700 | 0.366 | 0.220 |
| PyTorch (torch.compile) | 0.355 | — | 4.061 | — |
| JAX (jit) | 2.150 | — | 0.075 | — |
| Parakeet (par operators) | Not run on this backend | 2.883 | — | 0.375 |
| Parakeet (loop, 1T) | Not run on this backend | 6.604 | — | 0.270 |
| NumPy (slicing) | — | 35.785 | — | 0.036 |
| Numba (parallel) | — | 1.457 | — | 0.593 |
| PyTorch (conv2d) | — | 164.059 | — | 0.186 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.659 | Not run on this backend | 0.358 | — |
| JAX (associative_scan) | 1.142 | — | 1.037 | — |
| Parakeet (parallel scan) | Not run on this backend | 2.057 | — | 0.450 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.892 | — | 0.406 |
| Parakeet (1T) | Not run on this backend | 27.895 | — | 0.161 |
| SciPy (lfilter) | — | 111.727 | — | 0.112 |
| Numba (1T) | — | 37.543 | — | 0.154 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.617 | 11.790 | 1.105 | 0.644 |
| Parakeet (comprehension) | 1.658 | 11.730 | 0.903 | 0.555 |
| PyTorch (torch.compile) | 0.775 | — | 2.067 | — |
| JAX (jit) | 0.919 | — | 0.474 | — |
| Parakeet (loop, 1T) | Not run on this backend | 81.978 | — | 0.330 |
| NumPy (matmul + add.at) | — | 136.833 | — | 0.141 |
| Numba (parallel) | — | 10.812 | — | 2.279 |
| PyTorch (cdist + scatter) | — | 129.171 | — | 0.127 |
| scikit-learn (KMeans, 1 iter) | — | 29.966 | — | 0.081 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.36/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.755 | Not run on this backend | 0.537 | — |
| Parakeet (Biotite sequences to score) | 11.812 | 2.339 | 0.739 | 0.379 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.471 | — | 0.272 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.961 | — | 0.720 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.172 | — | 0.573 |
| Biopython (C PairwiseAligner) | — | 13.198 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.304 | — | 0.023 |
| parasail (C SIMD) | — | 9.956 | — | 0.010 |
| Numba (parallel) | — | 0.382 | — | 1.169 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.567 | Not run on this backend | 0.678 | — |
| Parakeet (list[str] to result) | 2.620 | 0.954 | 0.652 | 0.226 |
| Parakeet (pandas Arrow strings to result) | 2.223 | 0.671 | 0.380 | 0.218 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.321 | — | 0.448 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.668 | — | 0.172 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.951 | — | 0.165 |
| edlib (C++ Myers) | — | 6.238 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.789 | — | 0.005 |
| Numba (parallel) | — | 0.202 | — | 1.798 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.203 | Not run on this backend | 1.100 | — |
| PyTorch (torch.compile float32) | 0.862 | — | 3.146 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.448 | — | 0.907 |
| Parakeet (tiled, 1T) | Not run on this backend | 33.008 | — | 0.316 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.596 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 287.021 | — | 0.286 |
| Numba (parallel) | — | 1.621 | — | 0.690 |
| SciPy (cdist jaccard) | — | 7,807.309 | — | 7.816 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.596 | Not run on this backend | 5.494 | — |
| Parakeet (comprehension) | 0.649 | Not run on this backend | 5.299 | — |
| Parakeet (Biotite atoms to result) | 2.352 | Not run on this backend | 5.317 | — |
| PyTorch (batched SVD) | 2.118 | 6.977 | 0.927 | 0.064 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.407 | — | 2.718 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.437 | — | 2.409 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.304 | — | 1.662 |
| NumPy (batched SVD) | — | 25.975 | — | 0.028 |
| Biotite (batched f32) | — | 23.566 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.173 | — | 2.487 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.442 | Not run on this backend | 0.308 | — |
| PyTorch (scatter_add) | 0.986 | — | 0.037 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 3.839 | — | 0.212 |
| Parakeet (scatter, 1T) | Not run on this backend | 41.235 | — | 0.176 |
| Parakeet (naive loop, 1T) | Not run on this backend | 26.141 | — | 0.159 |
| NumPy (6× bincount) | — | 50.124 | — | 0.055 |
| Numba (1T) | — | 20.141 | — | 0.445 |
| Numba (parallel) | — | 12.249 | — | 1.769 |
| PyTorch (scatter) | — | 18.826 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.134 | 1.148 | 0.531 | 0.269 |
| Parakeet (par.parfor) | 0.129 | 0.771 | 0.728 | 0.208 |
| Parakeet (NumPy) | 0.308 | 1.951 | 1.696 | 0.850 |
| Parakeet (Biotite atoms to result) | 2.755 | Not run on this backend | 2.298 | — |
| PyTorch (torch.compile) | 0.146 | — | 1.994 | — |
| JAX (jit) | 0.239 | — | 0.437 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.158 | — | 0.208 |
| NumPy (broadcast) | — | 37.796 | — | 0.047 |
| Biotite (dihedral) | — | 38.495 | — | 0.039 |
| Numba (parallel) | — | 0.384 | — | 0.813 |
| PyTorch (vectorized) | — | 7.234 | — | 0.007 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.237 | — | 1.391 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.938 | Not run on this backend | 0.580 | — |
| Parakeet (filter_pairs) | 1.885 | Not run on this backend | 0.618 | — |
| Parakeet (Biotite atoms to result) | 4.251 | 2.216 | 0.511 | 0.265 |
| PyTorch (cdist + nonzero) | 1.069 | — | 0.046 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.952 | — | 0.766 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.107 | — | 0.223 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.972 | — | 0.209 |
| Parakeet (loop, 1T) | Not run on this backend | 18.436 | — | 0.207 |
| SciPy (cKDTree.query_pairs) | — | 5.384 | — | 0.006 |
| Biotite (CellList) | — | 6.613 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.161 | — | 0.973 |
| SciPy (cdist full matrix) | — | 107.377 | — | 0.113 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 170.941 | 70.277 | 0.981 | 0.458 |
| Parakeet (FASTQ text pairs to result) | 232.424 | 102.446 | 0.935 | 0.443 |
| Parakeet (read comprehension) | Not run on this backend | 75.819 | — | 0.536 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 437.122 | — | 0.814 |
| Numba (parallel rolling) | — | 589.490 | — | 3.486 |
| Biotite (KmerAlphabet) | — | 4,317.204 | — | 4.395 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.469 | Not run on this backend | 1.053 | — |
| Parakeet (list[str] to result) | 8.997 | 1.780 | 0.306 | 0.135 |
| Parakeet (packed, multicore) | Not run on this backend | 0.546 | — | 0.473 |
| Parakeet (packed, 1T) | Not run on this backend | 10.098 | — | 0.396 |
| Numba (same unitig scoring, parallel) | — | 0.263 | — | 0.000 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.090 | Not run on this backend | 1.128 | — |
| Parakeet (list[str] to abundance) | 54.314 | 35.773 | 1.159 | 0.723 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.319 | — | 0.663 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 106.687 | — | 0.634 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 76.985 | — | 0.590 |
| Numba (parallel EC + EM) | — | 10.195 | — | 3.755 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.717 | 1.540 | 2.743 | 1.131 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.671 | — | 1.433 |
| Parakeet (1T) | Not run on this backend | 22.093 | — | 0.025 |
| Numba (parallel, 32T) | — | 42.000 | — | 10.019 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,871.914 | — | 1.877 |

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
| Parakeet (NumPy + scatter) | 2.650 | 1.038 | 1.426 | 0.562 |
| Parakeet (pandas, dense keys) | 2.809 | 1.165 | 0.741 | 0.481 |
| Parakeet (SeriesGroupBy .agg) | 2.761 | 1.139 | 0.559 | 0.373 |
| Parakeet (pandas, dynamic keys) | 4.571 | 1.909 | 1.343 | 0.645 |
| Parakeet (direct pd.DataFrame) | 5.064 | 2.223 | 0.871 | 0.550 |
| pandas (eager) | — | 14.246 | — | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.918 | 2.348 | 1.668 | 0.921 |
| Parakeet (direct pd.DataFrame) | 7.017 | 2.911 | 1.350 | 0.910 |
| pandas (eager) | — | 27.189 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.544 | 1.490 | 1.184 | 0.593 |
| Parakeet (direct pd.DataFrame) | 9.760 | 2.860 | 1.125 | 0.589 |
| pandas (eager) | — | 8.567 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.570 | 1.212 | 0.509 | 0.165 |
| Parakeet (direct pd.DataFrame) | 3.438 | 1.925 | 0.402 | 0.166 |
| pandas (eager) | — | 4.926 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.478 | 1.784 | 1.291 | 0.450 |
| Parakeet (direct pd.Series) | 4.775 | 1.908 | 0.572 | 0.446 |
| pandas (eager) | — | 22.090 | — | 0.029 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.188 | 4.282 | 1.079 | 0.269 |
| Parakeet (direct pd.Series) | 8.378 | 4.373 | 0.582 | 0.272 |
| pandas (eager) | — | 34.041 | — | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.608 | 0.706 | 0.370 | 0.199 |
| Parakeet (direct pd.Series Arrow) | 2.943 | 0.923 | 0.246 | 0.200 |
| pandas (eager, object str) | — | 18.076 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.426 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.586 | 4.436 | 0.539 | 0.301 |
| Parakeet (direct pd.Series Float64) | 10.021 | 5.125 | 0.394 | 0.304 |
| pandas (eager) | — | 22.837 | — | 0.026 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.313 | 1.148 | 0.337 | 0.208 |
| Parakeet (direct pd.DataFrame) | 3.170 | 1.524 | 0.232 | 0.209 |
| pandas (eager) | — | 19.040 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.818 | 0.168 | 0.227 | 0.134 |
| Python class + NumPy (eager) | — | 3.263 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.120 | 1.838 | 0.198 | 0.110 |
| Parakeet (Alphabet LUT) | 3.210 | 0.549 | 0.188 | 0.108 |
| Parakeet (loop) | 2.734 | Not run on this backend | 0.199 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.195 | — | 0.146 |
| NumPy (broadcast) | — | 8.585 | — | 0.009 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.858 | 0.290 | 1.593 | 0.915 |
| pandas (eager) | — | 0.353 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.881 | 0.465 | 0.265 | 0.330 |
| pandas (eager) | — | 1.335 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.125 | 0.897 | 0.321 | 0.153 |
| pandas (eager) | — | 5.731 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.463 | 0.670 | 0.528 | 0.380 |
| pandas (eager) | — | 3.152 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.156 | 0.528 |
| Parakeet (comprehension) | 0.243 | 0.311 |
| Parakeet (par.* combinators) | 0.233 | 0.309 |
| Parakeet (par.map) | 0.184 | 0.312 |
| Parakeet (for loop) | 0.207 | 0.318 |
| Numba (parallel) | 0.081 | 0.894 |
| Faiss (IndexFlatL2) | 0.051 | 0.001 |
| SciPy (cKDTree) | 2.296 | 0.003 |
| scikit-learn (brute) | 3.052 | 0.010 |
| PyKeOps | 0.063 | 3.862 |
| PyTorch (cdist) | 62.035 | 0.054 |
| NumPy | 7.250 | 0.012 |
| JAX jit (blocked GEMM) | 1.325 | 0.106 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.041 | 0.850 |
| Parakeet (par.nn helpers) | 1.003 | 0.629 |
| Parakeet (comprehension) | 1.028 | 0.737 |
| Parakeet (par.* combinators) | 0.961 | 0.703 |
| Parakeet (for loop) | 0.450 | 0.207 |
| Numba (parallel) | 6.000 | 1.143 |
| PyKeOps | 0.159 | 3.882 |
| SciPy (cdist) | 1.308 | 0.004 |
| PyTorch (cdist) | 63.107 | 0.099 |
| NumPy | 8.022 | 0.008 |
| JAX jit (blocked GEMM) | 0.525 | 0.053 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.229 | 0.032 |
| Parakeet (comprehension) | 1.228 | 0.002 |
| Parakeet (par.* combinators) | 1.186 | 0.002 |
| Parakeet (par.map) | 1.169 | 0.002 |
| Parakeet (for loop) | 1.144 | 0.002 |
| Numba (parallel) | 3.564 | 0.008 |
| Faiss (IndexFlatL2) | 0.843 | 0.002 |
| SciPy (cKDTree) | 9.672 | 0.010 |
| scikit-learn (brute) | 111.175 | 0.098 |
| PyKeOps | 5.997 | 0.009 |
| PyTorch (cdist) | 78.988 | 0.067 |
| NumPy | 307.923 | 0.309 |
| JAX jit (blocked GEMM) | 3.362 | 0.062 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.255 | 0.004 |
| Parakeet (par.nn helpers) | 3.167 | 0.004 |
| Parakeet (comprehension) | 3.177 | 0.004 |
| Parakeet (par.* combinators) | 3.144 | 0.004 |
| Parakeet (for loop) | 4.142 | 0.005 |
| Numba (parallel) | 5.035 | 0.010 |
| PyKeOps | 4.767 | 0.006 |
| SciPy (cdist) | 76.394 | 0.079 |
| PyTorch (cdist) | 79.532 | 0.154 |
| NumPy | 337.325 | 0.333 |
| JAX jit (blocked GEMM) | 4.022 | 0.107 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.983 | 0.609 |
| Parakeet (par.nn helpers) | 1.256 | 0.603 |
| Parakeet (par.* combinators) | 1.244 | 0.748 |
| PyTorch SDPA | 155.539 | 0.242 |
| NumPy | 4.346 | 0.055 |
| JAX jit (causal SDPA) | 0.971 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.597 | 0.406 |
| Parakeet (par.nn helpers) | 1.616 | 0.405 |
| Parakeet (par.* combinators) | 1.616 | 0.525 |
| PyTorch (cross_entropy) | 0.215 | 0.002 |
| NumPy | 2.286 | 0.003 |
| JAX jit (blocked logsumexp) | 1.611 | 0.109 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.502 | 0.254 |
| Parakeet (comprehension) | 0.422 | 0.239 |
| Parakeet (NumPy broadcast) | 0.392 | 0.245 |
| Parakeet (for loop) | 0.402 | 0.241 |
| Numba (parallel) | 0.086 | 1.534 |
| Numba (serial) | 0.298 | 0.300 |
| PyTorch (scatter_add) | 0.525 | 0.001 |
| NumPy | 0.743 | 0.001 |
| JAX jit (segment sum) | 0.415 | 0.060 |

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
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`ea806ea6cc04`](https://github.com/iskandr/parakeet/commit/ea806ea6cc0465f4d33b33e86e0b527c559237f3).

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
| Parakeet (planned) | 0.149 | 0.436 | 0.887 | 0.377 |
| Parakeet (source order) | 0.157 | 0.446 | 0.383 | 0.161 |
| JAX jit (factored) | 0.146 | 0.410 | 0.192 | 0.133 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.120 | 0.272 | 0.644 | 0.130 |
| Parakeet (source order) | 0.881 | 0.184 | 0.496 | 0.113 |
| JAX jit (factored) | 0.113 | 0.084 | 0.201 | 0.036 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.126 | 0.323 | 0.654 | 0.146 |
| Parakeet (source order) | 0.966 | 0.328 | 0.529 | 0.132 |
| JAX jit (factored) | 0.098 | 0.268 | 0.131 | 0.050 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.232 | 0.982 | 1.242 | 0.200 |
| Parakeet (separate projections) | 0.229 | 0.721 | 1.831 | 0.165 |
| JAX jit (factored) | 0.266 | 1.926 | 5.842 | 0.060 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.123 | Not run on this backend | 0.377 | — |
| Parakeet (NVRTC) | 0.124 | Not run on this backend | 0.112 | — |
| JAX jit | 0.165 | 0.174 | 0.120 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.222 | — | 0.252 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.445 | 1.800 | 0.925 | 0.551 |
| JAX jit (sorted segment reductions) | 0.481 | 5.048 | 0.313 | 0.194 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.642 | 1.387 | 0.386 | 0.284 |
| JAX jit (rolling hyperplane JVP) | 3.018 | 4.572 | 0.153 | 0.192 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.640 | 1.208 | 0.609 | 0.522 |
| JAX jit (rolling hyperplanes) | 3.214 | 1.633 | 0.152 | 0.140 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.999 | 0.315 | 0.572 | 0.419 |
| Parakeet (Arrow input) | 1.769 | 0.674 | 0.444 | 0.259 |
| pandas Categorical | — | 0.069 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.118 | 0.195 | 0.207 | 0.104 |
| JAX jit (static dictionary) | 0.100 | 0.086 | 0.203 | 0.132 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.214 | 0.544 | 0.424 | 0.308 |
| JAX jit (packed gather) | 0.108 | 0.254 | 0.098 | 0.051 |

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
| Parakeet | 0.518 | 1.429 | 2.532 | 0.323 |
| PyTorch matmul | 0.045 | 41.806 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.498 | 0.603 | 1.784 | 0.596 |
| PyTorch matmul | 0.075 | 9.939 | 0.000 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.504 | 0.861 | 2.456 | 0.243 |
| PyTorch matmul | 0.037 | 0.168 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.510 | 0.444 | 1.623 | 0.438 |
| PyTorch matmul | 0.077 | 0.086 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.853 | 1.219 | 0.006 | 0.364 |
| PyTorch eager | 0.486 | 1.178 | 0.001 | 0.001 |
| torch.compile | 0.578 | 0.380 | 1.481 | 1.756 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.664 | 17.079 | 9.014 | 5.109 |
| PyTorch eager | 6.694 | 10.027 | 0.007 | 0.012 |
| torch.compile | 3.002 | 5.410 | 11.182 | 5.158 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.528 | 0.641 | 3.423 | 0.855 |
| PyTorch eager | 0.082 | 0.096 | 0.102 | 0.026 |
| torch.compile | 0.189 | 0.160 | 6.275 | 14.127 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.585 | 1.196 | 3.454 | 0.599 |
| xarray with CuPy | 0.710 | — | 0.381 | — |
| xarray with NumPy | — | 5.553 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.831 | 1.171 | 0.684 | 0.454 |
| xarray with CuPy | 1.050 | — | 0.154 | — |
| xarray with NumPy | — | 7.719 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.274 | 1.039 | 0.498 | 0.268 |
| CuPy sparse | 0.739 | — | 10.250 | — |
| SciPy sparse | — | 6.285 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.310 | 0.499 | 0.556 | 0.320 |
| CuPy | 2.235 | — | 7.128 | — |
| Parakeet (Arrow batch to result) | 2.251 | 1.185 | 0.003 | 0.001 |
| NumPy | — | 0.642 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.457 | 5.191 | 4.047 | 0.731 |
| CuPy | 1.209 | — | 1.204 | — |
| NumPy | — | 3.558 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.646 | 0.330 | 2.278 | 0.839 |
| CuPy | 1.125 | — | 1.938 | — |
| NumPy | — | 3.438 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.389 | 0.457 | 0.766 | 0.602 |
| CuPy | 0.653 | — | 1.236 | — |
| NumPy | — | 0.706 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 0.366 | 1.286 | 0.482 |
| CuPy | 0.397 | — | 0.353 | — |
| NumPy | — | 0.440 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.409 | 0.729 | 1.008 | 0.806 |
| CuPy | 1.094 | — | 0.112 | — |
| NumPy | — | 1.275 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.242 | 0.170 | 1.095 | 0.279 |
| CuPy | 0.159 | — | 0.289 | — |
| NumPy | — | 0.426 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.345 | 0.030 | 0.237 | 0.117 |
| RDKit bulk (CPU) | 0.035 | 0.023 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.597 | 7.638 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.540 | 4.841 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.36/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.273 | 0.317 | 0.599 | 0.381 |
| JAX ragged_dot | 0.244 | 2.807 | 3.752 | 0.067 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 0.212 | 0.262 | 0.153 |
| CuPy | 0.540 | — | 0.682 | — |
| NumPy | — | 1.481 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 0.165 | 0.223 | 0.120 |
| CuPy | 0.334 | — | 0.208 | — |
| NumPy | — | 0.665 | — | 0.001 |

<!-- end measurements -->
