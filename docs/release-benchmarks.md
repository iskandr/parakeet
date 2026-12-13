# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.20 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.20) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.813 | 393.361 | 1.561 | 1.274 |
| Parakeet (comprehension) | 29.838 | 398.033 | 0.409 | 0.770 |
| Parakeet (par.* combinators) | 31.838 | 348.165 | 1.150 | 0.731 |
| Parakeet (par.map) | 29.848 | 399.262 | 0.409 | 0.781 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.961 | — | 0.324 | — |
| torch.compile | 18.311 | — | 9.725 | — |
| torch.compile (broadcast) | 75.690 | — | 7.522 | — |
| JAX jit | 130.465 | — | 0.456 | — |
| JAX jit (blocked GEMM) | 25.660 | 647.675 | 3.347 | 0.865 |
| Faiss (IndexFlatL2) | 18.542 | 917.861 | 0.138 | 1.049 |
| PyKeOps | 43.353 | 1,201.135 | 0.251 | 7.459 |
| Numba (parallel) | — | 1,546.666 | — | 2.716 |
| SciPy (cKDTree) | — | 6,491.011 | — | 7.175 |
| scikit-learn (brute) | — | 9,757.361 | — | 9.804 |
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
| Parakeet (NumPy style) · untiled | 7.637 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.727 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.786 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.815 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.542 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.950 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.519 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.907 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.644 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.599 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.268 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.125 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.460 | 2,298.032 | 2.845 | 2.698 |
| Parakeet (par.nn helpers) | 68.769 | 2,285.343 | 0.477 | 2.595 |
| Parakeet (comprehension) | 68.732 | 2,271.012 | 1.480 | 2.582 |
| Parakeet (par.* combinators) | 68.802 | 2,274.895 | 0.468 | 2.529 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.340 | — | 0.112 | — |
| torch.compile | 35.407 | — | 6.321 | — |
| torch.compile (broadcast) | 93.067 | — | 4.534 | — |
| JAX jit | 148.755 | — | 10.018 | — |
| JAX jit (blocked GEMM) | 49.236 | 3,857.251 | 2.179 | 4.844 |
| PyKeOps | 47.219 | 2,262.156 | 0.189 | 8.476 |
| Numba (parallel) | — | 2,278.132 | — | 3.913 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.547 | 525.029 | 4.451 | 1.341 |
| Parakeet (par.nn helpers) | 20.154 | 531.440 | 0.370 | 1.265 |
| Parakeet (par.* combinators) | 18.096 | 463.770 | 4.248 | 1.288 |
| CuPy | 123.071 | — | 7.374 | — |
| PyTorch SDPA | 13.290 | 100,544.124 | 0.114 | 103.678 |
| torch.compile | 13.532 | — | 0.215 | — |
| JAX jit | 22.533 | — | 3.611 | — |
| JAX jit (causal SDPA) | 22.591 | 1,762.444 | 0.760 | 1.822 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.638 | 8.501 | 0.620 | 0.290 |
| Parakeet (comprehension) | 13.792 | 11.494 | 0.558 | 0.298 |
| Parakeet (NumPy broadcast) | 13.712 | 9.499 | 0.414 | 0.288 |
| Parakeet (for loop) | 13.779 | 12.641 | 0.464 | 0.290 |
| CuPy | 26.489 | — | 1.441 | — |
| PyTorch (scatter_add) | 26.476 | 59.694 | 0.126 | 0.060 |
| torch.compile | 13.424 | — | 1.466 | — |
| JAX jit | 16.473 | — | 0.250 | — |
| JAX jit (segment sum) | 25.732 | 55.186 | 0.219 | 0.164 |
| Numba (parallel) | — | 10.895 | — | 2.610 |
| Numba (serial) | — | 38.309 | — | 0.384 |
| NumPy | — | 104.896 | — | 0.109 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 127.108 | Not run on this backend | 2.035 | — |
| Parakeet (BFS->DFS, CUDA) | 134.674 | Not run on this backend | 1.731 | — |
| XGBoost (CUDA hist, 1 tree) | 9.655 | — | 0.097 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 21.595 | — | 0.826 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.554 | — | 0.954 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 20.965 | — | 0.790 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.255 | — | 1.088 |
| scikit-learn (HistGB) | — | 69.738 | — | 0.099 |
| LightGBM (1 tree) | — | 4.369 | — | 0.036 |
| XGBoost (hist, 1 tree) | — | 3.130 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 83.256 | Not run on this backend | 0.087 | — |
| Parakeet (BFS->DFS, CUDA) | 91.183 | Not run on this backend | 0.093 | — |
| XGBoost (CUDA hist, 1 tree) | 8.806 | — | 0.012 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.471 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.546 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 7.706 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.340 | — | 0.005 |
| scikit-learn (HistGB) | — | 55.015 | — | 0.073 |
| LightGBM (1 tree) | — | 5.973 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.796 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.999 | 2,023.279 | 3.134 | 2.236 |
| Parakeet (par.nn helpers) | 37.904 | 2,005.166 | 0.336 | 2.277 |
| Parakeet (par.* combinators) | 37.725 | 2,050.268 | 0.810 | 2.329 |
| CuPy | 75.090 | — | 0.944 | — |
| PyTorch (cross_entropy) | 20.180 | 708.621 | 0.045 | 0.774 |
| torch.compile | 12.847 | — | 2.904 | — |
| JAX jit | 15.492 | — | 4.839 | — |
| JAX jit (blocked logsumexp) | 22.238 | 1,788.846 | 1.255 | 1.916 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.600 | 24.201 | 0.710 | 0.151 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.938 | 31.749 | 13.092 | 7.430 | 5.7e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 3.041 | 30.806 | 7.233 | 7.421 | 5.9e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 3.178 | Not run on this backend | 14.390 | — | 7.2e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 2.944 | Not run on this backend | 9.994 | — | 7.2e-05 | — | 102 |
| torch.compile FP32 | 4.780 | 58.995 | 19.111 | 22.625 | 5.5e-08 | 1e-07 | — |
| torch.compile TF32 | 4.722 | — | 7.327 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 5.003 | — | 13.005 | — | 7e-05 | — | — |
| JAX jit FP32 | 3.231 | 29.709 | 26.407 | 1.176 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.524 | — | 8.215 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 24.328 | 182.125 | 0.055 | 0.339 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.340 | 322.835 | 12.718 | 13.762 | 1.6e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 14.245 | 257.640 | 9.119 | 12.527 | 1.6e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 7.704 | Not run on this backend | 13.227 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 6.697 | Not run on this backend | 9.736 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.671 | 124.878 | 16.095 | 10.693 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 7.476 | — | 12.102 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 8.258 | — | 12.670 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.309 | 219.001 | 44.159 | 1.128 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 8.940 | — | 10.741 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.288 | 977.089 | 0.083 | 1.456 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 60.411 | 1,264.088 | 13.139 | 23.702 | 1.6e-07 | 1.2e-07 | 273 |
| Parakeet par.nn.Module FP32 | 57.970 | 1,078.490 | 12.621 | 23.091 | 1.6e-07 | 1.3e-07 | 246 |
| Parakeet NumPy functional TF32 | 24.217 | Not run on this backend | 13.322 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 23.906 | Not run on this backend | 12.081 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.615 | 864.519 | 20.399 | 14.778 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.631 | — | 16.805 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.117 | — | 14.939 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 47.685 | 969.290 | 45.415 | 2.177 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.061 | — | 11.476 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.20/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 17.421 | 0.809 |
| Parakeet TF32 PTX | 6.867 | 25.175 |
| Parakeet TF32 NVRTC | 7.261 | 18.250 |
| Parakeet TF32 nvcc | 7.674 | 17.836 |
| torch.compile FP32 | 10.153 | 4.315 |
| torch.compile TF32 | 7.754 | 0.978 |
| torch.compile SDPA TF32 | 7.909 | 1.041 |
| JAX jit FP32 | 11.624 | 40.825 |
| JAX jit TF32 | 6.373 | 10.193 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.004 | 2,018.104 | 0.776 | 3.595 |
| Parakeet (2D comprehension) | 25.320 | 1,946.022 | 0.407 | 2.159 |
| PyTorch (CUDA eager) | 301.995 | — | 0.379 | — |
| PyTorch (CUDA torch.compile) | 16.464 | — | 165.672 | — |
| JAX (CUDA jit) | 23.963 | — | 7.379 | — |
| Numba (parallel) | — | 986.822 | — | 1.738 |
| PyTorch (shifted stencil) | — | 16,264.602 | — | 15.137 |
| JAX (jit shifted stencil) | — | 1,922.401 | — | 2.765 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 27.123 | 1,223.641 | 3.906 | 1.990 |
| Parakeet (online parfor, O(N) mem) | 848.494 | 1,711.250 | 1.586 | 2.365 |
| PyTorch (CUDA eager) | 47.292 | — | 0.422 | — |
| PyTorch (CUDA torch.compile) | 16.497 | — | 42.164 | — |
| JAX (CUDA jit) | 12.476 | — | 6.708 | — |
| SciPy (cdist + logsumexp) | — | 19,913.646 | — | 19.511 |
| Numba (parallel online) | — | 975.185 | — | 2.791 |
| PyTorch (cdist + logsumexp) | — | 2,992.274 | — | 3.134 |
| JAX (jit + logsumexp) | — | 1,386.047 | — | 1.446 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.118 | 597.672 | 0.385 | 0.769 |
| Parakeet (NumPy vectorized) | 10.455 | 619.796 | 0.740 | 1.025 |
| PyTorch (CUDA eager) | 872.950 | — | 0.876 | — |
| JAX (CUDA jit) | 35.239 | — | 0.243 | — |
| NumPy (vectorized RK4) | — | 34,829.030 | — | 40.103 |
| Numba (parallel) | — | 584.124 | — | 1.109 |
| PyTorch (vectorized RK4) | — | 8,989.701 | — | 8.122 |
| JAX (jit + fori_loop) | — | 4,934.797 | — | 5.253 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 815.272 | 834.476 | 1.790 | 1.209 |
| Parakeet (par.value_and_grad) | 68.773 | 1,886.841 | 1.177 | 2.255 |
| Parakeet (closed-form grad) | 68.810 | 1,987.293 | 0.932 | 2.184 |
| PyTorch (CUDA autograd) | 45.378 | — | 0.208 | — |
| JAX (CUDA jit + value_and_grad) | 32.249 | — | 0.619 | — |
| NumPy (vectorized GD) | — | 2,099.527 | — | 2.096 |
| Numba (parallel) | — | 123.688 | — | 1.369 |
| PyTorch (autograd GD) | — | 6,482.612 | — | 7.762 |
| JAX (jit + value_and_grad) | — | 4,862.938 | — | 4.576 |
| scikit-learn (L-BFGS solver) | — | 542.542 | — | 0.474 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.604 | 24.693 | 0.461 | 0.693 |
| JAX (sorted segment sum) | 6.815 | — | 0.287 | — |
| Parakeet (comprehension) | Not run on this backend | 21.045 | — | 0.276 |
| Parakeet (loop, 1T) | Not run on this backend | 24.226 | — | 0.303 |
| SciPy (scipy.sparse CSR) | — | 50.840 | — | 0.054 |
| Numba (parallel) | — | 14.796 | — | 1.003 |
| PyTorch (sparse CSR mm) | — | 18.597 | — | 0.045 |
| JAX (jit segment_sum) | — | 192.895 | — | 0.382 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.743 | 1.649 | 0.503 | 0.262 |
| JAX (batched anti-diagonals) | 5.710 | — | 0.209 | — |
| Parakeet (loop, 1T) | Not run on this backend | 25.834 | — | 0.248 |
| Numba (parallel) | — | 0.855 | — | 0.889 |
| NumPy (anti-diagonal batched) | — | 936.878 | — | 0.981 |
| PyTorch (anti-diagonal batched) | — | 165.653 | — | 0.164 |
| JAX (vmap + lax.scan) | — | 52.073 | — | 0.370 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.759 | 2.453 | 0.535 | 0.265 |
| JAX (jit + lax.scan) | 3.826 | 35.592 | 0.201 | 0.236 |
| NumPy (batched vectorized) | — | 341.008 | — | 0.357 |
| Numba (parallel) | — | 1.347 | — | 1.388 |
| PyTorch (batched vectorized) | — | 75.718 | — | 0.065 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.683 | 3.611 | 0.693 | 1.587 |
| Parakeet (par.map) | 0.708 | Not run on this backend | 0.371 | — |
| Parakeet (comprehension) | 0.694 | 3.871 | 0.336 | 0.187 |
| PyTorch (torch.compile) | 0.159 | — | 5.042 | — |
| PyTorch (eager) | 0.670 | — | 0.097 | — |
| JAX (jit) | 0.390 | — | 0.282 | — |
| Parakeet (par operators) | Not run on this backend | 3.646 | — | 0.198 |
| Parakeet (loop, 1T) | Not run on this backend | 3.784 | — | 0.189 |
| NumPy (broadcast) | — | 130.615 | — | 0.129 |
| Numba (parallel) | — | 1.825 | — | 0.872 |
| Numba (1T) | — | 79.380 | — | 0.308 |
| PyTorch (CPU) | — | 1,016.797 | — | 1.142 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.207 | Not run on this backend | 0.296 | — |
| Parakeet (comprehension) | 0.199 | 3.514 | 0.332 | 0.177 |
| JAX (jit) | 4.334 | — | 0.153 | — |
| Parakeet (par operators) | Not run on this backend | 3.595 | — | 0.178 |
| Parakeet (loop, 1T) | Not run on this backend | 80.764 | — | 0.236 |
| NumPy (vectorized) | — | 1,200.586 | — | 0.975 |
| Numba (parallel) | — | 5.915 | — | 0.573 |
| Numba (1T) | — | 75.912 | — | 0.261 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.437 | Not run on this backend | 0.631 | — |
| Parakeet (NumPy) | 0.431 | 1.215 | 0.606 | 0.208 |
| Parakeet (comprehension) | 0.439 | 1.237 | 0.621 | 0.216 |
| PyTorch (torch.compile) | 0.519 | — | 1.637 | — |
| JAX (jit) | 0.558 | — | 2.501 | — |
| Parakeet (par operators) | Not run on this backend | 1.310 | — | 0.218 |
| Parakeet (loop, 1T) | Not run on this backend | 17.277 | — | 0.274 |
| NumPy (broadcast) | — | 871.600 | — | 0.870 |
| Numba (parallel) | — | 1.777 | — | 0.485 |
| PyTorch (broadcast) | — | 293.654 | — | 0.266 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.536 | 7.828 | 0.496 | 0.324 |
| Parakeet (par.parfor) | 0.560 | Not run on this backend | 0.390 | — |
| Parakeet (comprehension) | 0.775 | 14.182 | 0.556 | 0.317 |
| PyTorch (torch.compile) | 0.351 | — | 6.290 | — |
| JAX (jit) | 2.147 | — | 0.118 | — |
| Parakeet (par operators) | Not run on this backend | 11.690 | — | 0.291 |
| Parakeet (loop, 1T) | Not run on this backend | 14.966 | — | 0.250 |
| NumPy (slicing) | — | 21.261 | — | 0.023 |
| Numba (parallel) | — | 1.731 | — | 0.467 |
| PyTorch (conv2d) | — | 45.988 | — | 0.077 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.648 | Not run on this backend | 0.553 | — |
| JAX (associative_scan) | 0.902 | — | 2.042 | — |
| Parakeet (parallel scan) | Not run on this backend | 10.827 | — | 0.237 |
| Parakeet (SciPy lfilter) | Not run on this backend | 11.506 | — | 0.494 |
| Parakeet (1T) | Not run on this backend | 27.771 | — | 0.188 |
| SciPy (lfilter) | — | 208.567 | — | 0.057 |
| Numba (1T) | — | 22.730 | — | 0.137 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.579 | 13.970 | 1.175 | 0.475 |
| Parakeet (comprehension) | 1.628 | 13.668 | 0.980 | 0.468 |
| PyTorch (torch.compile) | 0.587 | — | 2.873 | — |
| JAX (jit) | 0.953 | — | 0.717 | — |
| Parakeet (loop, 1T) | Not run on this backend | 76.283 | — | 0.367 |
| NumPy (matmul + add.at) | — | 122.407 | — | 0.123 |
| Numba (parallel) | — | 8.727 | — | 2.791 |
| PyTorch (cdist + scatter) | — | 253.805 | — | 0.238 |
| scikit-learn (KMeans, 1 iter) | — | 46.938 | — | 0.093 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.20/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.474 | Not run on this backend | 0.731 | — |
| Parakeet (Biotite sequences to score) | 19.495 | 3.782 | 1.038 | 0.429 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.918 | — | 0.302 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.328 | — | 0.475 |
| Parakeet (traceback, 1T) | Not run on this backend | 15.678 | — | 0.596 |
| Biopython (C PairwiseAligner) | — | 13.591 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 21.491 | — | 0.023 |
| parasail (C SIMD) | — | 11.599 | — | 0.012 |
| Numba (parallel) | — | 0.339 | — | 1.154 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.422 | Not run on this backend | 1.127 | — |
| Parakeet (list[str] to result) | 5.705 | 1.898 | 0.816 | 0.281 |
| Parakeet (pandas Arrow strings to result) | 5.794 | 1.650 | 0.482 | 0.284 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.802 | — | 0.626 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.189 | — | 0.236 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.757 | — | 0.228 |
| edlib (C++ Myers) | — | 6.794 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.517 | — | 0.005 |
| Numba (parallel) | — | 0.138 | — | 2.200 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.347 | Not run on this backend | 2.129 | — |
| PyTorch (torch.compile float32) | 0.812 | — | 4.634 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 29.280 | — | 1.737 |
| Parakeet (tiled, 1T) | Not run on this backend | 50.571 | — | 0.407 |
| Parakeet (naive loop, 1T) | Not run on this backend | 51.677 | — | 0.205 |
| RDKit (C++ BulkTanimoto) | — | 277.871 | — | 0.278 |
| Numba (parallel) | — | 1.666 | — | 0.747 |
| SciPy (cdist jaccard) | — | 7,018.751 | — | 7.231 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.966 | Not run on this backend | 6.343 | — |
| Parakeet (comprehension) | 1.006 | Not run on this backend | 6.349 | — |
| Parakeet (Biotite atoms to result) | 2.340 | Not run on this backend | 6.025 | — |
| PyTorch (batched SVD) | 2.188 | 6.693 | 1.116 | 0.034 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.961 | — | 2.599 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.940 | — | 2.303 |
| Parakeet (naive loop, 1T) | Not run on this backend | 10.019 | — | 1.845 |
| NumPy (batched SVD) | — | 25.680 | — | 0.026 |
| Biotite (batched f32) | — | 24.671 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.693 | — | 2.573 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.491 | Not run on this backend | 0.378 | — |
| PyTorch (scatter_add) | 0.994 | — | 0.051 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 19.719 | — | 0.288 |
| Parakeet (scatter, 1T) | Not run on this backend | 22.801 | — | 0.206 |
| Parakeet (naive loop, 1T) | Not run on this backend | 18.697 | — | 0.203 |
| NumPy (6× bincount) | — | 46.519 | — | 0.049 |
| Numba (1T) | — | 8.795 | — | 0.237 |
| Numba (parallel) | — | 60.311 | — | 2.874 |
| PyTorch (scatter) | — | 30.407 | — | 0.028 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.287 | 2.335 | 0.823 | 0.363 |
| Parakeet (par.parfor) | 0.245 | 1.320 | 0.495 | 0.257 |
| Parakeet (NumPy) | 0.424 | 6.076 | 1.912 | 1.482 |
| Parakeet (Biotite atoms to result) | 2.539 | Not run on this backend | 6.164 | — |
| PyTorch (torch.compile) | 0.137 | — | 2.439 | — |
| JAX (jit) | 0.304 | — | 0.497 | — |
| Parakeet (loop, 1T) | Not run on this backend | 9.995 | — | 0.251 |
| NumPy (broadcast) | — | 37.643 | — | 0.043 |
| Biotite (dihedral) | — | 40.037 | — | 0.042 |
| Numba (parallel) | — | 0.353 | — | 0.853 |
| PyTorch (vectorized) | — | 13.057 | — | 0.016 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.706 | — | 4.413 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 4.199 | Not run on this backend | 0.579 | — |
| Parakeet (filter_pairs) | 3.882 | Not run on this backend | 0.685 | — |
| Parakeet (Biotite atoms to result) | 6.647 | 3.834 | 0.510 | 0.300 |
| PyTorch (cdist + nonzero) | 0.993 | — | 0.059 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.306 | — | 0.756 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.902 | — | 0.254 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.723 | — | 0.246 |
| Parakeet (loop, 1T) | Not run on this backend | 16.529 | — | 0.247 |
| SciPy (cKDTree.query_pairs) | — | 5.227 | — | 0.006 |
| Biotite (CellList) | — | 7.250 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.318 | — | 1.195 |
| SciPy (cdist full matrix) | — | 101.376 | — | 0.106 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 136.909 | 131.138 | 0.920 | 0.530 |
| Parakeet (FASTQ text pairs to result) | 219.345 | 153.152 | 0.960 | 0.532 |
| Parakeet (read comprehension) | Not run on this backend | 136.343 | — | 0.604 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 236.964 | — | 0.619 |
| Numba (parallel rolling) | — | 478.245 | — | 3.858 |
| Biotite (KmerAlphabet) | — | 5,726.648 | — | 8.713 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.106 | Not run on this backend | 1.244 | — |
| Parakeet (list[str] to result) | 8.925 | 4.080 | 0.368 | 0.182 |
| Parakeet (packed, multicore) | Not run on this backend | 1.116 | — | 0.541 |
| Parakeet (packed, 1T) | Not run on this backend | 8.521 | — | 0.458 |
| Numba (same unitig scoring, parallel) | — | 0.309 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 19.584 | Not run on this backend | 1.214 | — |
| Parakeet (list[str] to abundance) | 80.570 | 55.357 | 1.823 | 0.779 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.770 | — | 0.679 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 135.084 | — | 0.679 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 68.415 | — | 0.592 |
| Numba (parallel EC + EM) | — | 10.543 | — | 4.283 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 25.414 | 4.326 | 2.945 | 0.978 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.493 | — | 1.629 |
| Parakeet (1T) | Not run on this backend | 22.184 | — | 0.029 |
| Numba (parallel, 32T) | — | 14.711 | — | 11.408 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,875.086 | — | 1.872 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.715 | 1.513 | 1.038 | 0.639 |
| Parakeet (pandas, dense keys) | 2.758 | 1.799 | 0.663 | 0.893 |
| Parakeet (SeriesGroupBy .agg) | 2.758 | 1.744 | 0.428 | 0.486 |
| Parakeet (pandas, dynamic keys) | 14.106 | 2.515 | 1.189 | 0.929 |
| Parakeet (direct pd.DataFrame) | 15.723 | 14.384 | 0.899 | 0.949 |
| pandas (eager) | — | 20.510 | — | 0.028 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 69.026 | 56.055 | 1.416 | 1.348 |
| Parakeet (direct pd.DataFrame) | 70.826 | 68.926 | 1.240 | 1.313 |
| pandas (eager) | — | 39.896 | — | 0.043 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 24.003 | 19.961 | 0.933 | 1.096 |
| Parakeet (direct pd.DataFrame) | 30.417 | 23.871 | 0.858 | 0.737 |
| pandas (eager) | — | 7.928 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.941 | 1.669 | 0.503 | 0.342 |
| Parakeet (direct pd.DataFrame) | 4.449 | 3.049 | 0.328 | 0.259 |
| pandas (eager) | — | 4.450 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.602 | 2.095 | 0.888 | 0.809 |
| Parakeet (direct pd.Series) | 13.010 | 2.416 | 0.591 | 0.587 |
| pandas (eager) | — | 19.566 | — | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 17.718 | 5.429 | 0.758 | 0.490 |
| Parakeet (direct pd.Series) | 20.380 | 5.595 | 0.559 | 0.332 |
| pandas (eager) | — | 36.077 | — | 0.028 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.124 | 1.708 | 0.481 | 0.424 |
| Parakeet (direct pd.Series Arrow) | 3.968 | 2.182 | 0.349 | 0.265 |
| pandas (eager, object str) | — | 17.062 | — | 0.020 |
| pandas (eager, pyarrow str) | — | 16.458 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.035 | 10.757 | 0.630 | 0.590 |
| Parakeet (direct pd.Series Float64) | 14.173 | 12.313 | 0.442 | 0.344 |
| pandas (eager) | — | 24.252 | — | 0.028 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.568 | 2.753 | 0.371 | 0.323 |
| Parakeet (direct pd.DataFrame) | 3.241 | 3.610 | 0.272 | 0.279 |
| pandas (eager) | — | 19.294 | — | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.844 | 0.302 | 0.286 | 0.205 |
| Python class + NumPy (eager) | — | 1.474 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.422 | 2.229 | 0.257 | 0.163 |
| Parakeet (Alphabet LUT) | 2.199 | 1.043 | 0.244 | 0.163 |
| Parakeet (loop) | 2.672 | Not run on this backend | 0.254 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.530 | — | 0.194 |
| NumPy (broadcast) | — | 5.745 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 22.200 | 1.290 | 1.470 | 1.172 |
| pandas (eager) | — | 0.360 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.153 | 0.834 | 0.330 | 0.223 |
| pandas (eager) | — | 0.828 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.245 | 1.889 | 0.376 | 0.283 |
| pandas (eager) | — | 4.676 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.750 | 1.583 | 0.420 | 0.383 |
| pandas (eager) | — | 5.208 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.409 | 0.704 |
| Parakeet (comprehension) | 0.449 | 0.344 |
| Parakeet (par.* combinators) | 0.360 | 0.345 |
| Parakeet (par.map) | 0.402 | 0.336 |
| Parakeet (for loop) | 0.320 | 0.361 |
| Numba (parallel) | 0.038 | 0.991 |
| Faiss (IndexFlatL2) | 0.056 | 0.004 |
| SciPy (cKDTree) | 7.666 | 0.009 |
| scikit-learn (brute) | 1.035 | 0.018 |
| PyKeOps | 0.070 | 5.631 |
| PyTorch (cdist) | 197.120 | 0.231 |
| NumPy | 8.798 | 0.020 |
| JAX jit (blocked GEMM) | 0.565 | 0.206 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.192 | 0.357 |
| Parakeet (par.nn helpers) | 1.220 | 0.255 |
| Parakeet (comprehension) | 1.177 | 0.283 |
| Parakeet (par.* combinators) | 1.170 | 0.246 |
| Parakeet (for loop) | 1.012 | 0.251 |
| Numba (parallel) | 0.088 | 1.546 |
| PyKeOps | 0.171 | 5.536 |
| SciPy (cdist) | 1.285 | 0.010 |
| PyTorch (cdist) | 197.248 | 0.199 |
| NumPy | 9.266 | 0.011 |
| JAX jit (blocked GEMM) | 0.970 | 0.093 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.491 | 0.003 |
| Parakeet (comprehension) | 1.416 | 0.002 |
| Parakeet (par.* combinators) | 1.246 | 0.002 |
| Parakeet (par.map) | 1.427 | 0.002 |
| Parakeet (for loop) | 1.301 | 0.002 |
| Numba (parallel) | 2.717 | 0.004 |
| Faiss (IndexFlatL2) | 0.755 | 0.007 |
| SciPy (cKDTree) | 13.146 | 0.018 |
| scikit-learn (brute) | 16.390 | 0.019 |
| PyKeOps | 2.165 | 0.015 |
| PyTorch (cdist) | 203.471 | 0.232 |
| NumPy | 226.562 | 0.235 |
| JAX jit (blocked GEMM) | 4.944 | 0.106 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.903 | 0.007 |
| Parakeet (par.nn helpers) | 5.006 | 0.006 |
| Parakeet (comprehension) | 5.004 | 0.006 |
| Parakeet (par.* combinators) | 4.823 | 0.006 |
| Parakeet (for loop) | 4.060 | 0.005 |
| Numba (parallel) | 3.936 | 0.005 |
| PyKeOps | 4.122 | 0.006 |
| SciPy (cdist) | 91.025 | 0.085 |
| PyTorch (cdist) | 231.164 | 0.277 |
| NumPy | 278.070 | 0.266 |
| JAX jit (blocked GEMM) | 10.800 | 0.117 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.383 | 0.679 |
| Parakeet (par.nn helpers) | 1.413 | 0.626 |
| Parakeet (par.* combinators) | 1.358 | 0.720 |
| PyTorch SDPA | 491.482 | 0.615 |
| NumPy | 6.692 | 0.147 |
| JAX jit (causal SDPA) | 3.189 | 0.182 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.339 | 0.330 |
| Parakeet (par.nn helpers) | 1.288 | 0.320 |
| Parakeet (par.* combinators) | 1.257 | 0.381 |
| PyTorch (cross_entropy) | 0.390 | 0.008 |
| NumPy | 3.444 | 0.004 |
| JAX jit (blocked logsumexp) | 3.217 | 0.171 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.496 | 0.292 |
| Parakeet (comprehension) | 0.513 | 0.274 |
| Parakeet (NumPy broadcast) | 0.487 | 0.270 |
| Parakeet (for loop) | 0.522 | 0.273 |
| Numba (parallel) | 0.096 | 2.293 |
| Numba (serial) | 0.243 | 0.331 |
| PyTorch (scatter_add) | 0.409 | 0.001 |
| NumPy | 0.622 | 0.001 |
| JAX jit (segment sum) | 0.675 | 0.085 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.20 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`65109954dcff`](https://github.com/iskandr/parakeet/commit/65109954dcff26bd0c97b71bd8ef4fcaf8eeac34).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.20/benchmarks)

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
| Parakeet (planned) | 0.192 | 0.535 | 1.084 | 0.508 |
| Parakeet (source order) | 0.187 | 0.689 | 0.422 | 0.156 |
| JAX jit (factored) | 0.286 | 0.929 | 0.297 | 0.099 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.133 | 0.416 | 0.692 | 0.177 |
| Parakeet (source order) | 0.876 | 0.232 | 0.545 | 0.152 |
| JAX jit (factored) | 0.277 | 0.157 | 0.267 | 0.066 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.143 | 0.311 | 0.698 | 0.186 |
| Parakeet (source order) | 0.956 | 0.666 | 0.575 | 0.170 |
| JAX jit (factored) | 0.289 | 0.478 | 0.214 | 0.070 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.252 | 0.821 | 1.433 | 0.176 |
| Parakeet (separate projections) | 0.250 | 0.806 | 2.031 | 0.167 |
| JAX jit (factored) | 0.434 | 3.237 | 6.084 | 0.067 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.152 | Not run on this backend | 0.293 | — |
| Parakeet (NVRTC) | 0.142 | Not run on this backend | 0.118 | — |
| JAX jit | 0.299 | 0.693 | 0.110 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.351 | — | 0.298 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.446 | 3.741 | 1.094 | 0.722 |
| JAX jit (sorted segment reductions) | 0.608 | 5.511 | 0.487 | 0.407 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.551 | 1.950 | 0.467 | 0.262 |
| JAX jit (rolling hyperplane JVP) | 3.322 | 7.406 | 0.264 | 0.273 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.593 | 1.823 | 0.795 | 0.595 |
| JAX jit (rolling hyperplanes) | 4.112 | 3.534 | 0.281 | 0.306 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.404 | 1.380 | 0.649 | 0.523 |
| Parakeet (Arrow input) | 6.090 | 7.756 | 0.427 | 0.193 |
| pandas Categorical | — | 0.059 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.135 | 2.306 | 0.277 | 0.158 |
| JAX jit (static dictionary) | 0.257 | 0.286 | 0.108 | 0.090 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.238 | 0.854 | 0.575 | 0.499 |
| JAX jit (packed gather) | 0.312 | 0.728 | 0.138 | 0.103 |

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
| Parakeet | 0.580 | 1.451 | 3.052 | 0.239 |
| PyTorch matmul | 0.062 | 66.723 | 0.275 | 0.072 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.578 | 1.981 | 2.025 | 0.234 |
| PyTorch matmul | 0.100 | 6.866 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.591 | 1.229 | 2.747 | 0.217 |
| PyTorch matmul | 0.041 | 70.899 | 0.205 | 0.074 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.593 | 0.836 | 1.833 | 0.221 |
| PyTorch matmul | 0.099 | 8.153 | 0.001 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.508 | 2.545 | 0.006 | 0.404 |
| PyTorch eager | 0.617 | 13.823 | 0.002 | 0.005 |
| torch.compile | 0.614 | 0.506 | 1.906 | 1.948 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 11.027 | 234.405 | 8.932 | 8.486 |
| PyTorch eager | 7.349 | 49.812 | 0.009 | 0.043 |
| torch.compile | 3.291 | 31.474 | 6.143 | 4.345 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.605 | 1.584 | 3.630 | 0.891 |
| PyTorch eager | 0.096 | 0.298 | 0.129 | 0.026 |
| torch.compile | 0.178 | 0.250 | 5.832 | 4.320 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.663 | 1.940 | 4.003 | 0.747 |
| xarray with CuPy | 0.777 | — | 0.377 | — |
| xarray with NumPy | — | 3.529 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 5.500 | 2.051 | 0.829 | 1.606 |
| xarray with CuPy | 1.090 | — | 0.176 | — |
| xarray with NumPy | — | 8.508 | — | 0.017 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.322 | 2.908 | 0.563 | 0.306 |
| CuPy sparse | 0.783 | — | 12.420 | — |
| SciPy sparse | — | 6.472 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.472 | 1.503 | 0.617 | 0.326 |
| CuPy | 2.269 | — | 8.332 | — |
| Parakeet (Arrow batch to result) | 2.469 | 2.921 | 0.005 | 0.002 |
| NumPy | — | 0.498 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 15.063 | 14.935 | 4.607 | 0.897 |
| CuPy | 1.278 | — | 1.592 | — |
| NumPy | — | 3.491 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.242 | 0.800 | 2.241 | 0.965 |
| CuPy | 1.125 | — | 2.464 | — |
| NumPy | — | 7.518 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.554 | 1.079 | 0.755 | 0.527 |
| CuPy | 0.645 | — | 1.514 | — |
| NumPy | — | 0.696 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.309 | 0.811 | 1.943 | 0.426 |
| CuPy | 0.399 | — | 0.399 | — |
| NumPy | — | 0.464 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.567 | 1.664 | 1.016 | 0.720 |
| CuPy | 1.109 | — | 0.127 | — |
| NumPy | — | 1.172 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 0.519 | 1.207 | 0.243 |
| CuPy | 0.156 | — | 0.375 | — |
| NumPy | — | 0.307 | — | 0.000 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 0.162 | 0.285 | 0.156 |
| RDKit bulk (CPU) | 0.037 | 0.023 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.420 | 8.347 | 0.013 | 0.009 |
| RDKit parse and bulk (CPU) | 7.415 | 5.148 | 0.008 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.20/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.299 | 0.849 | 0.772 | 0.569 |
| JAX ragged_dot | 0.352 | 5.630 | 4.144 | 0.150 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 0.470 | 0.315 | 0.199 |
| CuPy | 0.549 | — | 0.894 | — |
| NumPy | — | 1.569 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.240 | 0.309 | 0.275 | 0.161 |
| CuPy | 0.325 | — | 0.257 | — |
| NumPy | — | 0.962 | — | 0.001 |

<!-- end measurements -->
