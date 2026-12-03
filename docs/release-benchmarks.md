# Release benchmarks

<a id="overview"></a>

Parakeet v1.42.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.42.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.444 | 491.792 | 0.848 | 1.123 |
| Parakeet (comprehension) | 29.429 | 471.293 | 0.745 | 0.873 |
| Parakeet (par.* combinators) | 31.456 | 452.281 | 0.584 | 0.900 |
| Parakeet (par.map) | 29.450 | 516.153 | 0.290 | 0.789 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.131 | — | 0.224 | — |
| torch.compile | 19.545 | — | 5.284 | — |
| torch.compile (broadcast) | 79.448 | — | 6.823 | — |
| JAX jit | 130.139 | — | 0.314 | — |
| JAX jit (blocked GEMM) | 24.559 | 786.770 | 2.063 | 1.014 |
| Faiss (IndexFlatL2) | 17.856 | 86.908 | 0.089 | 0.092 |
| PyKeOps | 42.701 | 1,043.012 | 0.154 | 5.823 |
| Numba (parallel) | — | 1,277.194 | — | 2.178 |
| SciPy (cKDTree) | — | 2,385.753 | — | 2.373 |
| scikit-learn (brute) | — | 7,521.702 | — | 7.774 |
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
| Parakeet (NumPy style) · untiled | 6.383 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.129 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.388 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.131 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.136 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.177 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.135 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.176 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.151 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.333 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.162 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.329 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.027 | 1,941.076 | 1.863 | 2.387 |
| Parakeet (par.nn helpers) | 68.041 | 1,989.356 | 0.337 | 2.244 |
| Parakeet (comprehension) | 67.851 | 1,942.099 | 0.984 | 2.321 |
| Parakeet (par.* combinators) | 68.095 | 1,879.483 | 0.332 | 2.067 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.233 | — | 0.090 | — |
| torch.compile | 37.082 | — | 3.740 | — |
| torch.compile (broadcast) | 97.740 | — | 3.146 | — |
| JAX jit | 149.619 | — | 6.924 | — |
| JAX jit (blocked GEMM) | 48.901 | 2,994.527 | 1.343 | 3.501 |
| PyKeOps | 46.528 | 1,925.878 | 0.138 | 6.809 |
| Numba (parallel) | — | 2,231.103 | — | 3.458 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.513 | 2,822.963 | 2.503 | 2.862 |
| Parakeet (par.nn helpers) | 19.487 | 2,509.753 | 0.260 | 2.801 |
| Parakeet (par.* combinators) | 19.839 | 21,224.836 | 0.310 | 20.656 |
| CuPy | 125.804 | — | 4.867 | — |
| PyTorch SDPA | 13.925 | 77,502.420 | 0.062 | 89.145 |
| torch.compile | 14.027 | — | 0.106 | — |
| JAX jit | 23.880 | — | 3.012 | — |
| JAX jit (causal SDPA) | 23.964 | 1,378.902 | 0.507 | 1.349 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.358 | 4.240 | 0.418 | 0.229 |
| Parakeet (comprehension) | 13.369 | 4.252 | 0.376 | 0.222 |
| Parakeet (NumPy broadcast) | 13.355 | 4.107 | 0.276 | 0.217 |
| Parakeet (for loop) | 13.360 | 4.150 | 0.313 | 0.227 |
| CuPy | 26.339 | — | 0.863 | — |
| PyTorch (scatter_add) | 26.318 | 50.768 | 0.065 | 0.059 |
| torch.compile | 13.210 | — | 0.916 | — |
| JAX jit | 13.046 | — | 0.155 | — |
| JAX jit (segment sum) | 25.174 | 54.382 | 0.145 | 0.122 |
| Numba (parallel) | — | 4.958 | — | 1.857 |
| Numba (serial) | — | 35.301 | — | 0.576 |
| NumPy | — | 96.418 | — | 0.095 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 90.577 | Not run on this backend | 1.606 | — |
| Parakeet (BFS->DFS, CUDA) | 91.384 | Not run on this backend | 1.314 | — |
| XGBoost (CUDA hist, 1 tree) | 26.653 | — | 0.181 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 24.197 | — | 0.833 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.401 | — | 0.920 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 22.350 | — | 1.003 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.820 | — | 1.043 |
| scikit-learn (HistGB) | — | 111.334 | — | 0.153 |
| LightGBM (1 tree) | — | 21.328 | — | 0.050 |
| XGBoost (hist, 1 tree) | — | 11.210 | — | 0.027 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 51.496 | Not run on this backend | 0.052 | — |
| Parakeet (BFS->DFS, CUDA) | 51.912 | Not run on this backend | 0.052 | — |
| XGBoost (CUDA hist, 1 tree) | 27.727 | — | 0.021 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.027 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.449 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.544 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.054 | — | 0.005 |
| scikit-learn (HistGB) | — | 91.835 | — | 0.093 |
| LightGBM (1 tree) | — | 21.331 | — | 0.041 |
| XGBoost (hist, 1 tree) | — | 10.882 | — | 0.018 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.570 | 1,224.622 | 1.476 | 1.427 |
| Parakeet (par.nn helpers) | 37.663 | 1,257.454 | 0.240 | 1.394 |
| Parakeet (par.* combinators) | 37.482 | 1,132.075 | 0.561 | 1.224 |
| CuPy | 77.538 | — | 0.608 | — |
| PyTorch (cross_entropy) | 20.809 | 621.503 | 0.020 | 0.680 |
| torch.compile | 13.779 | — | 1.787 | — |
| JAX jit | 16.134 | — | 4.377 | — |
| JAX jit (blocked logsumexp) | 22.571 | 950.827 | 0.714 | 1.037 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.504 | 114.009 | 0.506 | 0.176 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 3.573 | 36.939 | 9.509 | 9.172 | 1.7e-07 | 9.2e-08 | 72 |
| Parakeet par.nn.Module FP32 | 4.366 | 47.511 | 7.523 | 8.530 | 1.1e-07 | 1.2e-07 | 86 |
| Parakeet NumPy functional TF32 | 3.003 | Not run on this backend | 9.784 | — | 7.5e-05 | — | 95 |
| Parakeet par.nn.Module TF32 | 3.664 | Not run on this backend | 9.752 | — | 7.6e-05 | — | 94 |
| torch.compile FP32 | 2.929 | 98.252 | 12.124 | 23.660 | 6.3e-08 | 1e-07 | — |
| torch.compile TF32 | 2.857 | — | 4.394 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 2.943 | — | 7.564 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.100 | 30.661 | 16.209 | 1.219 | 1.2e-07 | 1.4e-07 | — |
| JAX jit TF32 | 1.606 | — | 5.294 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.043 | 465.230 | 0.025 | 0.606 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 25.898 | 376.823 | 12.044 | 16.668 | 2.3e-07 | 2e-07 | 126 |
| Parakeet par.nn.Module FP32 | 27.329 | 399.242 | 7.816 | 15.311 | 2.3e-07 | 2.2e-07 | 148 |
| Parakeet NumPy functional TF32 | 7.418 | Not run on this backend | 18.923 | — | 7.9e-05 (1 outlier leaf) | — | 142 |
| Parakeet par.nn.Module TF32 | 8.507 | Not run on this backend | 9.528 | — | 7.8e-05 | — | 164 |
| torch.compile FP32 | 8.287 | 288.076 | 9.556 | 12.045 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.561 | — | 7.216 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.762 | — | 7.735 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.255 | 232.834 | 25.767 | 1.251 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.178 | — | 6.952 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.231 | 1,567.200 | 0.060 | 1.816 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 100.190 | 2,062.671 | 10.717 | 30.719 | 2.4e-07 | 1.3e-07 | 183 |
| Parakeet par.nn.Module FP32 | 102.042 | 2,088.073 | 10.286 | 27.989 | 2.5e-07 | 1.2e-07 | 215 |
| Parakeet NumPy functional TF32 | 26.298 | Not run on this backend | 6.701 | — | 8.2e-05 (3 outlier leaves) | — | 195 |
| Parakeet par.nn.Module TF32 | 29.085 | Not run on this backend | 6.132 | — | 8.2e-05 (4 outlier leaves) | — | 227 |
| torch.compile FP32 | 44.745 | 1,177.889 | 13.336 | 17.454 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.036 | — | 10.113 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.998 | — | 10.326 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.703 | 1,144.786 | 27.900 | 2.460 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.641 | — | 7.794 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.42.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.962 | 0.526 |
| Parakeet TF32 PTX | 8.586 | 28.089 |
| Parakeet TF32 NVRTC | 7.387 | 23.783 |
| Parakeet TF32 nvcc | 7.482 | 24.754 |
| torch.compile FP32 | 8.333 | 12.305 |
| torch.compile TF32 | 4.753 | 7.208 |
| torch.compile SDPA TF32 | 4.854 | 7.458 |
| JAX jit FP32 | 9.576 | 27.285 |
| JAX jit TF32 | 5.131 | 7.433 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.773 | 1,416.008 | 0.455 | 3.018 |
| Parakeet (2D comprehension) | 25.211 | 1,155.691 | 0.324 | 1.444 |
| PyTorch (CUDA eager) | 301.570 | — | 0.411 | — |
| PyTorch (CUDA torch.compile) | 19.947 | — | 109.438 | — |
| JAX (CUDA jit) | 29.700 | — | 5.807 | — |
| Numba (parallel) | — | 1,325.240 | — | 2.159 |
| PyTorch (shifted stencil) | — | 12,850.341 | — | 11.472 |
| JAX (jit shifted stencil) | — | 64,428.617 | — | 65.203 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.847 | 5,061.701 | 2.359 | 6.200 |
| Parakeet (online parfor, O(N) mem) | 875.760 | 895.745 | 1.240 | 1.214 |
| PyTorch (CUDA eager) | 46.547 | — | 0.274 | — |
| PyTorch (CUDA torch.compile) | 16.120 | — | 24.085 | — |
| JAX (CUDA jit) | 12.220 | — | 4.346 | — |
| SciPy (cdist + logsumexp) | — | 25,481.304 | — | 26.637 |
| Numba (parallel online) | — | 992.342 | — | 2.818 |
| PyTorch (cdist + logsumexp) | — | 2,276.744 | — | 2.317 |
| JAX (jit + logsumexp) | — | 1,212.046 | — | 1.449 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.425 | 584.261 | 0.296 | 0.781 |
| Parakeet (NumPy vectorized) | 9.611 | 582.864 | 0.438 | 0.926 |
| PyTorch (CUDA eager) | 871.042 | — | 0.878 | — |
| JAX (CUDA jit) | 34.846 | — | 0.214 | — |
| NumPy (vectorized RK4) | — | 55,734.707 | — | 72.757 |
| Numba (parallel) | — | 539.331 | — | 1.062 |
| PyTorch (vectorized RK4) | — | 33,601.750 | — | 32.085 |
| JAX (jit + fori_loop) | — | 6,547.573 | — | 6.725 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 22,111.614 | 523.483 | 22.966 | 0.776 |
| Parakeet (par.value_and_grad) | 70.163 | 2,612.218 | 1.139 | 2.834 |
| Parakeet (closed-form grad) | 68.561 | 2,402.756 | 0.777 | 2.609 |
| PyTorch (CUDA autograd) | 35.148 | — | 0.202 | — |
| JAX (CUDA jit + value_and_grad) | 31.093 | — | 0.403 | — |
| NumPy (vectorized GD) | — | 2,164.240 | — | 2.699 |
| Numba (parallel) | — | 556.310 | — | 1.860 |
| PyTorch (autograd GD) | — | 6,021.544 | — | 6.585 |
| JAX (jit + value_and_grad) | — | 2,316.865 | — | 2.372 |
| scikit-learn (L-BFGS solver) | — | 564.124 | — | 0.487 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.284 | 25.543 | 0.321 | 0.632 |
| JAX (sorted segment sum) | 6.558 | — | 0.170 | — |
| Parakeet (comprehension) | Not run on this backend | 25.150 | — | 0.305 |
| Parakeet (loop, 1T) | Not run on this backend | 30.566 | — | 0.327 |
| SciPy (scipy.sparse CSR) | — | 123.282 | — | 0.121 |
| Numba (parallel) | — | 32.561 | — | 1.485 |
| PyTorch (sparse CSR mm) | — | 80.318 | — | 0.102 |
| JAX (jit segment_sum) | — | 189.831 | — | 0.428 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.499 | 1.698 | 0.325 | 0.226 |
| JAX (batched anti-diagonals) | 4.354 | — | 0.155 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.719 | — | 0.237 |
| Numba (parallel) | — | 1.749 | — | 0.968 |
| NumPy (anti-diagonal batched) | — | 3,207.547 | — | 3.157 |
| PyTorch (anti-diagonal batched) | — | 693.415 | — | 0.726 |
| JAX (vmap + lax.scan) | — | 53.298 | — | 0.397 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.282 | 2.935 | 0.368 | 0.274 |
| JAX (jit + lax.scan) | 2.992 | 40.354 | 0.146 | 0.248 |
| NumPy (batched vectorized) | — | 405.590 | — | 0.412 |
| Numba (parallel) | — | 2.354 | — | 1.468 |
| PyTorch (batched vectorized) | — | 141.477 | — | 0.148 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.206 | 4.002 | 0.339 | 1.885 |
| Parakeet (par.map) | 0.200 | Not run on this backend | 0.274 | — |
| Parakeet (comprehension) | 0.200 | 4.063 | 0.252 | 0.197 |
| PyTorch (torch.compile) | 0.141 | — | 3.187 | — |
| PyTorch (eager) | 0.663 | — | 0.059 | — |
| JAX (jit) | 0.273 | — | 0.163 | — |
| Parakeet (par operators) | Not run on this backend | 3.861 | — | 0.210 |
| Parakeet (loop, 1T) | Not run on this backend | 3.996 | — | 0.202 |
| NumPy (broadcast) | — | 181.289 | — | 0.178 |
| Numba (parallel) | — | 3.541 | — | 1.070 |
| Numba (1T) | — | 97.248 | — | 0.344 |
| PyTorch (CPU) | — | 953.638 | — | 1.087 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.149 | Not run on this backend | 0.258 | — |
| Parakeet (comprehension) | 0.149 | 3.460 | 0.283 | 0.197 |
| JAX (jit) | 4.217 | — | 0.132 | — |
| Parakeet (par operators) | Not run on this backend | 3.490 | — | 0.204 |
| Parakeet (loop, 1T) | Not run on this backend | 86.213 | — | 0.252 |
| NumPy (vectorized) | — | 1,146.980 | — | 1.206 |
| Numba (parallel) | — | 6.314 | — | 0.432 |
| Numba (1T) | — | 79.885 | — | 0.277 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.390 | Not run on this backend | 0.535 | — |
| Parakeet (NumPy) | 2.851 | 18.002 | 1.849 | 0.527 |
| Parakeet (comprehension) | 11.183 | 4.592 | 1.881 | 0.250 |
| PyTorch (torch.compile) | 0.411 | — | 1.132 | — |
| JAX (jit) | 0.486 | — | 1.769 | — |
| Parakeet (par operators) | Not run on this backend | 1.446 | — | 0.228 |
| Parakeet (loop, 1T) | Not run on this backend | 17.467 | — | 0.268 |
| NumPy (broadcast) | — | 845.351 | — | 0.837 |
| Numba (parallel) | — | 2.404 | — | 0.435 |
| PyTorch (broadcast) | — | 258.708 | — | 0.290 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.923 | 13.820 | 0.502 | 0.397 |
| Parakeet (par.parfor) | 0.538 | Not run on this backend | 0.304 | — |
| Parakeet (comprehension) | 0.856 | 17.027 | 0.333 | 0.334 |
| PyTorch (torch.compile) | 0.287 | — | 3.500 | — |
| JAX (jit) | 2.088 | — | 0.092 | — |
| Parakeet (par operators) | Not run on this backend | 10.799 | — | 0.271 |
| Parakeet (loop, 1T) | Not run on this backend | 56.822 | — | 0.320 |
| NumPy (slicing) | — | 33.245 | — | 0.034 |
| Numba (parallel) | — | 10.260 | — | 0.476 |
| PyTorch (conv2d) | — | 80.842 | — | 0.102 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.510 | Not run on this backend | 0.273 | — |
| JAX (associative_scan) | 0.811 | — | 1.509 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.897 | — | 0.368 |
| Parakeet (SciPy lfilter) | Not run on this backend | 15.950 | — | 0.226 |
| Parakeet (1T) | Not run on this backend | 36.105 | — | 0.208 |
| SciPy (lfilter) | — | 58.093 | — | 0.058 |
| Numba (1T) | — | 24.116 | — | 0.150 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.032 | 16.186 | 0.857 | 0.496 |
| Parakeet (comprehension) | 4.037 | 16.556 | 0.866 | 0.501 |
| PyTorch (torch.compile) | 0.437 | — | 2.019 | — |
| JAX (jit) | 0.871 | — | 0.469 | — |
| Parakeet (loop, 1T) | Not run on this backend | 2,962.481 | — | 3.523 |
| NumPy (matmul + add.at) | — | 150.029 | — | 0.150 |
| Numba (parallel) | — | 9.799 | — | 2.027 |
| PyTorch (cdist + scatter) | — | 211.805 | — | 0.211 |
| scikit-learn (KMeans, 1 iter) | — | 61.828 | — | 0.096 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.42.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.226 | Not run on this backend | 0.434 | — |
| Parakeet (Biotite sequences to score) | 11.811 | 4.606 | 0.653 | 0.550 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.404 | — | 0.431 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.715 | — | 0.564 |
| Parakeet (traceback, 1T) | Not run on this backend | 21.711 | — | 0.518 |
| Biopython (C PairwiseAligner) | — | 13.142 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 25.693 | — | 0.027 |
| parasail (C SIMD) | — | 9.979 | — | 0.010 |
| Numba (parallel) | — | 1.219 | — | 1.254 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.645 | Not run on this backend | 0.509 | — |
| Parakeet (list[str] to result) | 1.468 | 2.063 | 0.523 | 0.255 |
| Parakeet (pandas Arrow strings to result) | 1.257 | 1.471 | 0.337 | 0.260 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.820 | — | 0.557 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.988 | — | 0.218 |
| Parakeet (naive DP, multicore) | Not run on this backend | 8.366 | — | 0.275 |
| edlib (C++ Myers) | — | 8.491 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.856 | — | 0.005 |
| Numba (parallel) | — | 0.737 | — | 2.450 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.334 | Not run on this backend | 1.737 | — |
| PyTorch (torch.compile float32) | 0.760 | — | 3.791 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 33.190 | — | 3.570 |
| Parakeet (tiled, 1T) | Not run on this backend | 59.956 | — | 0.454 |
| Parakeet (naive loop, 1T) | Not run on this backend | 61.847 | — | 0.249 |
| RDKit (C++ BulkTanimoto) | — | 325.396 | — | 0.330 |
| Numba (parallel) | — | 2.342 | — | 0.728 |
| SciPy (cdist jaccard) | — | 7,442.503 | — | 7.429 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.122 | Not run on this backend | 3.957 | — |
| Parakeet (comprehension) | 0.917 | Not run on this backend | 3.689 | — |
| Parakeet (Biotite atoms to result) | 1.665 | Not run on this backend | 4.165 | — |
| PyTorch (batched SVD) | 1.792 | 15.452 | 0.839 | 0.033 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.073 | — | 3.986 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.031 | — | 3.462 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.870 | — | 2.844 |
| NumPy (batched SVD) | — | 29.362 | — | 0.032 |
| Biotite (batched f32) | — | 30.989 | — | 0.030 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.094 | — | 2.804 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.417 | Not run on this backend | 0.287 | — |
| PyTorch (scatter_add) | 0.839 | — | 0.050 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.465 | — | 0.351 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.059 | — | 0.244 |
| Parakeet (naive loop, 1T) | Not run on this backend | 27.916 | — | 0.233 |
| NumPy (6× bincount) | — | 76.596 | — | 0.092 |
| Numba (1T) | — | 15.687 | — | 0.303 |
| Numba (parallel) | — | 84.258 | — | 3.268 |
| PyTorch (scatter) | — | 38.984 | — | 0.033 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.173 | 2.115 | 0.564 | 0.443 |
| Parakeet (par.parfor) | 0.164 | 1.341 | 0.374 | 0.317 |
| Parakeet (NumPy) | 0.388 | 6.496 | 1.466 | 1.338 |
| Parakeet (Biotite atoms to result) | 1.531 | Not run on this backend | 5.755 | — |
| PyTorch (torch.compile) | 0.095 | — | 1.666 | — |
| JAX (jit) | 0.226 | — | 0.398 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.341 | — | 0.264 |
| NumPy (broadcast) | — | 50.788 | — | 0.042 |
| Biotite (dihedral) | — | 55.227 | — | 0.052 |
| Numba (parallel) | — | 0.984 | — | 1.131 |
| PyTorch (vectorized) | — | 25.490 | — | 0.032 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.038 | — | 5.726 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.406 | Not run on this backend | 0.430 | — |
| Parakeet (filter_pairs) | 1.426 | Not run on this backend | 0.498 | — |
| Parakeet (Biotite atoms to result) | 3.680 | 3.696 | 0.443 | 0.325 |
| PyTorch (cdist + nonzero) | 0.881 | — | 0.042 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.535 | — | 0.823 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.153 | — | 0.290 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.736 | — | 0.268 |
| Parakeet (loop, 1T) | Not run on this backend | 15.295 | — | 0.305 |
| SciPy (cKDTree.query_pairs) | — | 5.776 | — | 0.006 |
| Biotite (CellList) | — | 10.321 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 3.299 | — | 1.276 |
| SciPy (cdist full matrix) | — | 125.847 | — | 0.128 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 134.316 | 173.635 | 0.729 | 0.660 |
| Parakeet (FASTQ text pairs to result) | 204.521 | 180.730 | 0.723 | 1.302 |
| Parakeet (read comprehension) | Not run on this backend | 180.900 | — | 0.688 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 414.123 | — | 0.781 |
| Numba (parallel rolling) | — | 571.709 | — | 4.424 |
| Biotite (KmerAlphabet) | — | 7,300.523 | — | 9.992 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.857 | Not run on this backend | 0.868 | — |
| Parakeet (list[str] to result) | 7.454 | 5.894 | 0.284 | 0.220 |
| Parakeet (packed, multicore) | Not run on this backend | 1.583 | — | 0.680 |
| Parakeet (packed, 1T) | Not run on this backend | 10.011 | — | 0.623 |
| Numba (same unitig scoring, parallel) | — | 1.308 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 478.332 | Not run on this backend | 2.534 | — |
| Parakeet (list[str] to abundance) | 523.077 | 56.851 | 2.570 | 0.915 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 12.619 | — | 0.851 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 133.191 | — | 0.737 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 87.212 | — | 0.748 |
| Numba (parallel EC + EM) | — | 32.908 | — | 4.849 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.235 | 4.094 | 2.239 | 1.223 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.956 | — | 1.770 |
| Parakeet (1T) | Not run on this backend | 35.258 | — | 0.037 |
| Numba (parallel, 32T) | — | 9.992 | — | 12.136 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,654.086 | — | 2.638 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.298 | 1.646 | 0.785 | 0.534 |
| Parakeet (pandas, dense keys) | 1.854 | 3.009 | 0.563 | 0.974 |
| Parakeet (SeriesGroupBy .agg) | 1.868 | 3.152 | 0.399 | 0.617 |
| Parakeet (pandas, dynamic keys) | 16.967 | 52.698 | 0.896 | 0.799 |
| Parakeet (direct pd.DataFrame) | 20.895 | 56.429 | 0.665 | 0.793 |
| pandas (eager) | — | 22.162 | — | 0.029 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 55.854 | 50.003 | 0.882 | 0.688 |
| Parakeet (direct pd.DataFrame) | 59.308 | 58.651 | 0.709 | 0.749 |
| pandas (eager) | — | 40.550 | — | 0.044 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.914 | 13.732 | 0.723 | 1.054 |
| Parakeet (direct pd.DataFrame) | 12.620 | 18.137 | 0.647 | 0.696 |
| pandas (eager) | — | 9.540 | — | 0.023 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.103 | 2.870 | 0.311 | 0.332 |
| Parakeet (direct pd.DataFrame) | 3.966 | 7.124 | 0.211 | 0.275 |
| pandas (eager) | — | 5.026 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.403 | 2.007 | 0.332 | 0.590 |
| Parakeet (direct pd.Series) | 8.288 | 4.360 | 0.246 | 0.296 |
| pandas (eager) | — | 23.660 | — | 0.033 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.123 | 6.769 | 0.581 | 0.537 |
| Parakeet (direct pd.Series) | 14.611 | 8.989 | 0.425 | 0.359 |
| pandas (eager) | — | 30.007 | — | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.133 | 1.820 | 0.345 | 0.469 |
| Parakeet (direct pd.Series Arrow) | 1.607 | 2.160 | 0.232 | 0.279 |
| pandas (eager, object str) | — | 18.127 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 18.266 | — | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.181 | 11.812 | 0.430 | 0.670 |
| Parakeet (direct pd.Series Float64) | 11.243 | 12.980 | 0.336 | 0.359 |
| pandas (eager) | — | 24.955 | — | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.594 | 4.010 | 0.295 | 0.374 |
| Parakeet (direct pd.DataFrame) | 4.410 | 7.824 | 0.232 | 0.328 |
| pandas (eager) | — | 24.858 | — | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.956 | 0.397 | 0.225 | 0.217 |
| Python class + NumPy (eager) | — | 3.233 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.568 | 2.311 | 0.242 | 0.175 |
| Parakeet (Alphabet LUT) | 1.588 | 0.955 | 0.207 | 0.175 |
| Parakeet (loop) | 1.084 | Not run on this backend | 0.201 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.554 | — | 0.195 |
| NumPy (broadcast) | — | 15.975 | — | 0.013 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.246 | 1.960 | 1.257 | 1.084 |
| pandas (eager) | — | 0.384 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.526 | 1.584 | 0.276 | 0.239 |
| pandas (eager) | — | 1.308 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.741 | 4.784 | 0.288 | 0.295 |
| pandas (eager) | — | 7.632 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.010 | 1.716 | 0.327 | 0.626 |
| pandas (eager) | — | 3.701 | — | 0.006 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.508 | 0.504 |
| Parakeet (comprehension) | 0.571 | 0.392 |
| Parakeet (par.* combinators) | 0.515 | 0.424 |
| Parakeet (par.map) | 0.501 | 0.454 |
| Parakeet (for loop) | 0.582 | 0.425 |
| Numba (parallel) | 0.382 | 1.222 |
| Faiss (IndexFlatL2) | 1.404 | 0.004 |
| SciPy (cKDTree) | 9.293 | 0.011 |
| scikit-learn (brute) | 1.153 | 0.018 |
| PyKeOps | 0.498 | 6.801 |
| PyTorch (cdist) | 261.667 | 0.320 |
| NumPy | 10.346 | 0.025 |
| JAX jit (blocked GEMM) | 0.589 | 0.238 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.253 | 0.421 |
| Parakeet (par.nn helpers) | 1.152 | 0.302 |
| Parakeet (comprehension) | 0.979 | 0.325 |
| Parakeet (par.* combinators) | 1.364 | 0.295 |
| Parakeet (for loop) | 2.223 | 0.380 |
| Numba (parallel) | 0.710 | 2.120 |
| PyKeOps | 0.881 | 6.762 |
| SciPy (cdist) | 1.584 | 0.006 |
| PyTorch (cdist) | 245.975 | 0.265 |
| NumPy | 10.075 | 0.012 |
| JAX jit (blocked GEMM) | 1.540 | 0.109 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.513 | 0.002 |
| Parakeet (comprehension) | 1.498 | 0.001 |
| Parakeet (par.* combinators) | 1.336 | 0.002 |
| Parakeet (par.map) | 1.387 | 0.001 |
| Parakeet (for loop) | 1.358 | 0.001 |
| Numba (parallel) | 3.536 | 0.004 |
| Faiss (IndexFlatL2) | 1.790 | 0.003 |
| SciPy (cKDTree) | 13.688 | 0.016 |
| scikit-learn (brute) | 18.278 | 0.019 |
| PyKeOps | 3.078 | 6.264 |
| PyTorch (cdist) | 244.671 | 0.247 |
| NumPy | 285.028 | 0.284 |
| JAX jit (blocked GEMM) | 5.617 | 0.222 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.480 | 0.006 |
| Parakeet (par.nn helpers) | 4.353 | 0.005 |
| Parakeet (comprehension) | 4.047 | 0.004 |
| Parakeet (par.* combinators) | 4.206 | 0.004 |
| Parakeet (for loop) | 10.343 | 0.010 |
| Numba (parallel) | 5.021 | 0.006 |
| PyKeOps | 6.400 | 6.288 |
| SciPy (cdist) | 88.059 | 0.085 |
| PyTorch (cdist) | 261.274 | 0.297 |
| NumPy | 289.288 | 0.298 |
| JAX jit (blocked GEMM) | 12.231 | 0.199 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.539 | 0.287 |
| Parakeet (par.nn helpers) | 1.749 | 0.294 |
| Parakeet (par.* combinators) | 6.869 | 0.464 |
| PyTorch SDPA | 644.322 | 0.627 |
| NumPy | 7.471 | 0.013 |
| JAX jit (causal SDPA) | 3.472 | 0.131 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.650 | 0.311 |
| Parakeet (par.nn helpers) | 1.543 | 0.312 |
| Parakeet (par.* combinators) | 1.864 | 0.353 |
| PyTorch (cross_entropy) | 1.969 | 0.006 |
| NumPy | 4.309 | 0.005 |
| JAX jit (blocked logsumexp) | 4.210 | 0.164 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.706 | 0.296 |
| Parakeet (comprehension) | 0.717 | 0.313 |
| Parakeet (NumPy broadcast) | 0.810 | 0.309 |
| Parakeet (for loop) | 0.846 | 0.323 |
| Numba (parallel) | 1.567 | 3.641 |
| Numba (serial) | 0.326 | 0.408 |
| PyTorch (scatter_add) | 0.521 | 0.001 |
| NumPy | 0.756 | 0.001 |
| JAX jit (segment sum) | 1.035 | 0.128 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.42.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`636f7a7b7e93`](https://github.com/iskandr/parakeet/commit/636f7a7b7e939c6ec130e747416fa21ff093cf95).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.42.1/benchmarks)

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
| Parakeet (planned) | 0.150 | 0.491 | 0.788 | 0.515 |
| Parakeet (source order) | 0.145 | 0.481 | 0.026 | 0.019 |
| JAX jit (factored) | 0.165 | 0.901 | 0.237 | 0.108 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.096 | 0.545 | 0.508 | 0.183 |
| Parakeet (source order) | 0.818 | 0.397 | 0.421 | 0.164 |
| JAX jit (factored) | 0.185 | 0.147 | 0.183 | 0.081 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.100 | 0.645 | 0.513 | 0.207 |
| Parakeet (source order) | 0.913 | 0.659 | 0.442 | 0.198 |
| JAX jit (factored) | 0.216 | 0.498 | 0.137 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.328 | 1.008 | 0.923 | 0.198 |
| Parakeet (separate projections) | 0.240 | 1.053 | 1.289 | 0.211 |
| JAX jit (factored) | 0.316 | 2.844 | 4.535 | 0.134 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.132 | 2.457 | 0.638 | 0.281 |
| StableHLO (JAX PJRT) | 0.236 | 0.384 | 1.087 | 0.067 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.108 | Not run on this backend | 0.321 | — |
| Parakeet (NVRTC) | 0.107 | Not run on this backend | 0.088 | — |
| JAX jit | 0.244 | 0.712 | 0.082 | 0.027 |
| Parakeet (CPU) | Not run on this backend | 0.180 | — | 0.240 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.273 | 3.105 | 0.677 | 0.690 |
| JAX jit (sorted segment reductions) | 0.537 | 6.264 | 0.403 | 0.402 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.489 | 2.280 | 0.393 | 0.327 |
| JAX jit (rolling hyperplane JVP) | 3.168 | 8.138 | 0.192 | 0.316 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.436 | 2.090 | 0.464 | 0.561 |
| JAX jit (rolling hyperplanes) | 2.728 | 3.913 | 0.203 | 0.306 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.790 | 1.294 | 0.358 | 0.425 |
| Parakeet (Arrow input) | 4.771 | 7.232 | 0.253 | 0.205 |
| pandas Categorical | — | 0.044 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.113 | 1.737 | 0.208 | 0.170 |
| JAX jit (static dictionary) | 0.215 | 0.312 | 0.124 | 0.089 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.193 | 0.938 | 0.309 | 0.549 |
| JAX jit (packed gather) | 0.227 | 0.863 | 0.096 | 0.115 |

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
| Parakeet | 0.339 | 8.187 | 1.885 | 0.530 |
| PyTorch matmul | 0.034 | 65.752 | 0.170 | 0.065 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.327 | 3.226 | 1.278 | 0.519 |
| PyTorch matmul | 0.052 | 9.720 | 0.001 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.339 | 1.691 | 1.695 | 0.404 |
| PyTorch matmul | 0.027 | 67.636 | 0.135 | 0.068 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.339 | 0.907 | 1.102 | 0.444 |
| PyTorch matmul | 0.052 | 8.194 | 0.001 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.009 | 15.785 | 0.009 | 0.550 |
| PyTorch eager | 0.416 | 13.527 | 0.001 | 0.011 |
| torch.compile | 0.374 | 3.028 | 1.315 | 2.968 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.916 | 71.169 | 9.852 | 7.412 |
| PyTorch eager | 4.864 | 103.999 | 0.014 | 0.107 |
| torch.compile | 2.082 | 54.337 | 9.026 | 7.546 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.352 | 1.536 | 2.455 | 0.537 |
| PyTorch eager | 0.053 | 1.568 | 0.122 | 0.019 |
| torch.compile | 0.095 | 1.908 | 4.374 | 16.058 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.334 | 2.291 | 3.757 | 0.868 |
| xarray with CuPy | 0.467 | — | 0.327 | — |
| xarray with NumPy | — | 3.350 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.773 | 1.672 | 0.604 | 1.767 |
| xarray with CuPy | 0.702 | — | 0.121 | — |
| xarray with NumPy | — | 9.391 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.209 | 2.371 | 0.410 | 0.350 |
| CuPy sparse | 0.449 | — | 8.380 | — |
| SciPy sparse | — | 7.149 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.355 | 1.990 | 0.423 | 0.349 |
| CuPy | 1.337 | — | 5.748 | — |
| Parakeet (Arrow batch to result) | 1.573 | 2.937 | 0.002 | 0.003 |
| NumPy | — | 0.562 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.319 | 23.213 | 2.426 | 0.828 |
| CuPy | 0.748 | — | 1.011 | — |
| NumPy | — | 5.347 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.670 | 0.790 | 1.466 | 0.947 |
| CuPy | 0.666 | — | 1.615 | — |
| NumPy | — | 9.204 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.301 | 1.375 | 0.922 | 0.625 |
| CuPy | 0.393 | — | 0.998 | — |
| NumPy | — | 0.759 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.180 | 0.969 | 1.118 | 0.478 |
| CuPy | 0.239 | — | 0.263 | — |
| NumPy | — | 0.489 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.298 | 2.301 | 0.801 | 0.701 |
| CuPy | 0.689 | — | 0.083 | — |
| NumPy | — | 1.319 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.173 | 5.648 | 0.277 | 0.292 |
| CuPy | 0.089 | — | 0.302 | — |
| NumPy | — | 0.363 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 0.196 | 0.203 | 0.183 |
| RDKit bulk (CPU) | 0.023 | 0.040 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.164 | 9.294 | 0.009 | 0.011 |
| RDKit parse and bulk (CPU) | 4.937 | 5.721 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.42.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.189 | 0.912 | 0.391 | 0.594 |
| JAX ragged_dot | 0.242 | 6.211 | 2.503 | 0.192 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.170 | 0.666 | 0.216 | 0.250 |
| CuPy | 0.323 | — | 0.566 | — |
| NumPy | — | 1.829 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.173 | 0.496 | 0.199 | 0.212 |
| CuPy | 0.193 | — | 0.167 | — |
| NumPy | — | 1.071 | — | 0.001 |

<!-- end measurements -->
