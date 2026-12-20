# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.43 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.43) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.350 | 414.628 | 1.346 | 1.018 |
| Parakeet (comprehension) | 31.243 | 411.494 | 0.358 | 0.706 |
| Parakeet (par.* combinators) | 31.167 | 411.629 | 0.986 | 0.711 |
| Parakeet (par.map) | 31.218 | 411.439 | 0.358 | 0.703 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.300 | — | 0.204 | — |
| torch.compile | 18.749 | — | 8.748 | — |
| torch.compile (broadcast) | 74.853 | — | 6.850 | — |
| JAX jit | 130.105 | — | 0.486 | — |
| JAX jit (blocked GEMM) | 26.118 | 513.591 | 2.672 | 0.619 |
| Faiss (IndexFlatL2) | 20.228 | 207.815 | 0.085 | 0.380 |
| PyKeOps | 42.899 | 1,310.221 | 0.187 | 5.162 |
| Numba (parallel) | — | 1,904.674 | — | 3.297 |
| SciPy (cKDTree) | — | 3,829.613 | — | 3.958 |
| scikit-learn (brute) | — | 4,758.110 | — | 4.733 |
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
| Parakeet (NumPy style) · untiled | 7.626 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.640 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.646 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.713 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.392 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.708 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.457 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.763 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.315 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.088 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.986 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.977 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.535 | 844.472 | 2.699 | 1.699 |
| Parakeet (par.nn helpers) | 66.468 | 845.757 | 0.559 | 1.477 |
| Parakeet (comprehension) | 66.508 | 844.718 | 1.409 | 1.577 |
| Parakeet (par.* combinators) | 66.503 | 835.490 | 0.579 | 1.546 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.019 | — | 0.112 | — |
| torch.compile | 40.362 | — | 4.676 | — |
| torch.compile (broadcast) | 96.786 | — | 3.959 | — |
| JAX jit | 155.053 | — | 9.782 | — |
| JAX jit (blocked GEMM) | 55.634 | 1,807.762 | 2.333 | 3.118 |
| PyKeOps | 46.760 | 2,524.134 | 0.161 | 6.344 |
| Numba (parallel) | — | 2,828.032 | — | 3.957 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 21.469 | 406.033 | 4.670 | 1.028 |
| Parakeet (par.nn helpers) | 17.231 | 401.986 | 0.525 | 1.027 |
| Parakeet (par.* combinators) | 17.015 | 400.149 | 4.738 | 1.169 |
| CuPy | 129.090 | — | 5.759 | — |
| PyTorch SDPA | 12.676 | 28,848.535 | 0.021 | 31.324 |
| torch.compile | 12.759 | — | 0.138 | — |
| JAX jit | 26.531 | — | 4.509 | — |
| JAX jit (causal SDPA) | 26.563 | 3,043.585 | 0.702 | 2.735 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.078 | 7.319 | 0.547 | 0.261 |
| Parakeet (comprehension) | 13.423 | 7.496 | 0.370 | 0.248 |
| Parakeet (NumPy broadcast) | 13.429 | 7.215 | 0.331 | 0.255 |
| Parakeet (for loop) | 13.426 | 7.204 | 0.376 | 0.249 |
| CuPy | 26.400 | — | 1.063 | — |
| PyTorch (scatter_add) | 26.388 | 93.187 | 0.081 | 0.094 |
| torch.compile | 13.287 | — | 0.891 | — |
| JAX jit | 13.099 | — | 0.206 | — |
| JAX jit (segment sum) | 16.588 | 100.882 | 0.173 | 0.151 |
| Numba (parallel) | — | 6.005 | — | 1.328 |
| Numba (serial) | — | 56.030 | — | 0.545 |
| NumPy | — | 162.419 | — | 0.162 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.166 | Not run on this backend | 1.849 | — |
| Parakeet (BFS->DFS, CUDA) | 109.174 | Not run on this backend | 1.827 | — |
| XGBoost (CUDA hist, 1 tree) | 6.781 | — | 0.062 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 13.240 | — | 0.739 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.827 | — | 0.928 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.571 | — | 0.810 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.813 | — | 1.127 |
| scikit-learn (HistGB) | — | 165.046 | — | 0.196 |
| LightGBM (1 tree) | — | 3.514 | — | 0.636 |
| XGBoost (hist, 1 tree) | — | 2.164 | — | 0.343 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 63.981 | Not run on this backend | 0.066 | — |
| Parakeet (BFS->DFS, CUDA) | 63.935 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.324 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.163 | — | 0.007 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.464 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.227 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.444 | — | 0.004 |
| scikit-learn (HistGB) | — | 160.854 | — | 0.163 |
| LightGBM (1 tree) | — | 4.895 | — | 0.018 |
| XGBoost (hist, 1 tree) | — | 1.968 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.777 | 758.474 | 2.894 | 1.165 |
| Parakeet (par.nn helpers) | 38.747 | 758.329 | 0.269 | 1.157 |
| Parakeet (par.* combinators) | 38.939 | 757.144 | 0.722 | 1.271 |
| CuPy | 76.621 | — | 0.726 | — |
| PyTorch (cross_entropy) | 21.845 | 808.279 | 0.025 | 0.801 |
| torch.compile | 12.710 | — | 2.160 | — |
| JAX jit | 17.067 | — | 5.753 | — |
| JAX jit (blocked logsumexp) | 25.761 | 958.689 | 2.271 | 1.057 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.363 | 15.791 | 0.459 | 0.117 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.158 | 21.700 | 8.464 | 6.789 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.602 | 22.038 | 6.572 | 7.118 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.233 | Not run on this backend | 9.905 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.324 | Not run on this backend | 7.695 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.155 | 10.513 | 16.098 | 18.711 | 7.7e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.293 | — | 5.406 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.315 | — | 9.738 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.269 | 13.209 | 57.917 | 0.582 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.913 | — | 19.478 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.434 | 64.284 | 0.465 | 0.104 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.507 | 109.284 | 11.570 | 10.523 | 1.5e-07 | 1.8e-07 | 184 |
| Parakeet par.nn.Module FP32 | 11.330 | 111.199 | 8.556 | 10.814 | 1.6e-07 | 1.8e-07 | 192 |
| Parakeet NumPy functional TF32 | 5.708 | Not run on this backend | 14.043 | — | 7.8e-05 | — | 190 |
| Parakeet par.nn.Module TF32 | 5.955 | Not run on this backend | 9.443 | — | 7.8e-05 | — | 199 |
| torch.compile FP32 | 8.626 | 49.215 | 14.596 | 8.461 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.890 | — | 8.871 | — | 7.5e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.073 | — | 9.176 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.680 | 141.360 | 81.700 | 1.219 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.889 | — | 25.661 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.949 | 370.590 | 0.488 | 0.653 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 48.025 | 417.565 | 14.121 | 14.038 | 1.7e-07 | 1.4e-07 | 274 |
| Parakeet par.nn.Module FP32 | 49.495 | 424.750 | 10.753 | 15.599 | 1.7e-07 | 1.4e-07 | 255 |
| Parakeet NumPy functional TF32 | 16.377 | Not run on this backend | 10.140 | — | 8.2e-05 (4 outlier leaves) | — | 264 |
| Parakeet par.nn.Module TF32 | 17.678 | Not run on this backend | 8.508 | — | 8.2e-05 (6 outlier leaves) | — | 278 |
| torch.compile FP32 | 45.719 | 247.209 | 18.698 | 11.316 | 1.7e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.970 | — | 14.184 | — | 8.2e-05 (4 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.503 | — | 11.169 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.222 | 570.016 | 81.750 | 1.509 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 18.287 | — | 27.810 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.43/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.833 | 0.472 |
| Parakeet TF32 PTX | 5.418 | 20.517 |
| Parakeet TF32 NVRTC | 5.598 | 11.980 |
| Parakeet TF32 nvcc | 5.763 | 17.493 |
| torch.compile FP32 | 8.658 | 14.688 |
| torch.compile TF32 | 7.279 | 9.751 |
| torch.compile SDPA TF32 | 7.191 | 9.177 |
| JAX jit FP32 | 11.556 | 81.542 |
| JAX jit TF32 | 5.745 | 25.927 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 17.334 | 1,520.518 | 0.663 | 2.298 |
| Parakeet (2D comprehension) | 15.732 | 1,454.469 | 0.437 | 1.667 |
| PyTorch (CUDA eager) | 377.180 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.702 | — | 198.487 | — |
| JAX (CUDA jit) | 45.108 | — | 8.442 | — |
| Numba (parallel) | — | 1,233.476 | — | 2.113 |
| PyTorch (shifted stencil) | — | 15,312.771 | — | 15.267 |
| JAX (jit shifted stencil) | — | 3,903.114 | — | 3.747 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.142 | 455.728 | 2.713 | 1.301 |
| Parakeet (online parfor, O(N) mem) | 846.918 | 725.330 | 1.431 | 1.500 |
| PyTorch (CUDA eager) | 54.642 | — | 0.308 | — |
| PyTorch (CUDA torch.compile) | 17.646 | — | 26.404 | — |
| JAX (CUDA jit) | 14.288 | — | 5.297 | — |
| SciPy (cdist + logsumexp) | — | 25,204.716 | — | 25.158 |
| Numba (parallel online) | — | 1,190.363 | — | 2.764 |
| PyTorch (cdist + logsumexp) | — | 2,063.139 | — | 2.081 |
| JAX (jit + logsumexp) | — | 329.669 | — | 0.387 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.307 | 123.505 | 0.302 | 0.299 |
| Parakeet (NumPy vectorized) | 9.850 | 124.995 | 1.012 | 0.419 |
| PyTorch (CUDA eager) | 1,027.331 | — | 1.028 | — |
| JAX (CUDA jit) | 41.316 | — | 0.211 | — |
| NumPy (vectorized RK4) | — | 69,470.695 | — | 69.013 |
| Numba (parallel) | — | 735.665 | — | 1.171 |
| PyTorch (vectorized RK4) | — | 7,295.338 | — | 7.202 |
| JAX (jit + fori_loop) | — | 7,809.726 | — | 8.055 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 803.668 | 191.267 | 1.664 | 0.536 |
| Parakeet (par.value_and_grad) | 80.732 | 190.487 | 0.784 | 0.613 |
| Parakeet (closed-form grad) | 81.242 | 191.497 | 0.617 | 0.560 |
| PyTorch (CUDA autograd) | 42.077 | — | 0.109 | — |
| JAX (CUDA jit + value_and_grad) | 37.546 | — | 0.488 | — |
| NumPy (vectorized GD) | — | 579.123 | — | 0.568 |
| Numba (parallel) | — | 211.233 | — | 1.201 |
| PyTorch (autograd GD) | — | 399.671 | — | 0.401 |
| JAX (jit + value_and_grad) | — | 1,952.170 | — | 1.987 |
| scikit-learn (L-BFGS solver) | — | 241.948 | — | 0.242 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.446 | 7.585 | 0.359 | 0.443 |
| JAX (sorted segment sum) | 6.602 | — | 0.209 | — |
| Parakeet (comprehension) | Not run on this backend | 8.076 | — | 0.215 |
| Parakeet (loop, 1T) | Not run on this backend | 7.630 | — | 0.228 |
| SciPy (scipy.sparse CSR) | — | 55.944 | — | 0.059 |
| Numba (parallel) | — | 4.920 | — | 1.702 |
| PyTorch (sparse CSR mm) | — | 9.569 | — | 0.013 |
| JAX (jit segment_sum) | — | 132.389 | — | 0.242 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.693 | 1.870 | 0.596 | 0.179 |
| JAX (batched anti-diagonals) | 4.722 | — | 0.173 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.528 | — | 0.226 |
| Numba (parallel) | — | 1.717 | — | 0.687 |
| NumPy (anti-diagonal batched) | — | 518.056 | — | 0.522 |
| PyTorch (anti-diagonal batched) | — | 112.275 | — | 0.116 |
| JAX (vmap + lax.scan) | — | 91.995 | — | 0.341 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.192 | 0.586 | 0.756 | 0.244 |
| JAX (jit + lax.scan) | 3.592 | 40.834 | 0.162 | 0.181 |
| NumPy (batched vectorized) | — | 454.290 | — | 0.473 |
| Numba (parallel) | — | 1.572 | — | 1.014 |
| PyTorch (batched vectorized) | — | 38.359 | — | 0.037 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.192 | 6.411 | 0.472 | 2.080 |
| Parakeet (par.map) | 0.180 | Not run on this backend | 0.272 | — |
| Parakeet (comprehension) | 0.185 | 6.365 | 0.264 | 0.134 |
| PyTorch (torch.compile) | 0.185 | — | 4.017 | — |
| PyTorch (eager) | 0.759 | — | 0.052 | — |
| JAX (jit) | 0.238 | — | 0.194 | — |
| Parakeet (par operators) | Not run on this backend | 3.323 | — | 0.133 |
| Parakeet (loop, 1T) | Not run on this backend | 3.378 | — | 0.132 |
| NumPy (broadcast) | — | 120.542 | — | 0.143 |
| Numba (parallel) | — | 7.936 | — | 1.661 |
| Numba (1T) | — | 85.560 | — | 0.301 |
| PyTorch (CPU) | — | 380.716 | — | 0.400 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.183 | Not run on this backend | 0.237 | — |
| Parakeet (comprehension) | 0.181 | 3.621 | 0.274 | 0.127 |
| JAX (jit) | 4.396 | — | 0.089 | — |
| Parakeet (par operators) | Not run on this backend | 3.647 | — | 0.127 |
| Parakeet (loop, 1T) | Not run on this backend | 106.260 | — | 0.205 |
| NumPy (vectorized) | — | 1,345.097 | — | 1.362 |
| Numba (parallel) | — | 7.610 | — | 0.489 |
| Numba (1T) | — | 101.365 | — | 0.273 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.265 | Not run on this backend | 0.504 | — |
| Parakeet (NumPy) | 0.268 | 0.814 | 0.443 | 0.155 |
| Parakeet (comprehension) | 0.270 | 0.870 | 0.549 | 0.170 |
| PyTorch (torch.compile) | 0.569 | — | 1.151 | — |
| JAX (jit) | 0.484 | — | 2.050 | — |
| Parakeet (par operators) | Not run on this backend | 0.548 | — | 0.293 |
| Parakeet (loop, 1T) | Not run on this backend | 18.417 | — | 0.237 |
| NumPy (broadcast) | — | 861.871 | — | 0.869 |
| Numba (parallel) | — | 5.907 | — | 0.428 |
| PyTorch (broadcast) | — | 165.077 | — | 0.154 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.404 | 3.462 | 0.397 | 0.439 |
| Parakeet (par.parfor) | 0.379 | Not run on this backend | 0.350 | — |
| Parakeet (comprehension) | 0.381 | 3.541 | 0.360 | 0.339 |
| PyTorch (torch.compile) | 0.345 | — | 3.789 | — |
| JAX (jit) | 2.150 | — | 0.081 | — |
| Parakeet (par operators) | Not run on this backend | 3.483 | — | 0.216 |
| Parakeet (loop, 1T) | Not run on this backend | 6.617 | — | 0.263 |
| NumPy (slicing) | — | 40.116 | — | 0.043 |
| Numba (parallel) | — | 1.659 | — | 0.718 |
| PyTorch (conv2d) | — | 194.894 | — | 0.193 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.658 | Not run on this backend | 0.356 | — |
| JAX (associative_scan) | 1.130 | — | 1.042 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.589 | — | 0.420 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.677 | — | 0.259 |
| Parakeet (1T) | Not run on this backend | 28.027 | — | 0.161 |
| SciPy (lfilter) | — | 111.191 | — | 0.056 |
| Numba (1T) | — | 37.466 | — | 0.153 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.597 | 12.132 | 1.026 | 0.456 |
| Parakeet (comprehension) | 1.602 | 12.163 | 0.891 | 0.453 |
| PyTorch (torch.compile) | 0.766 | — | 2.071 | — |
| JAX (jit) | 0.911 | — | 0.450 | — |
| Parakeet (loop, 1T) | Not run on this backend | 78.678 | — | 0.330 |
| NumPy (matmul + add.at) | — | 136.388 | — | 0.138 |
| Numba (parallel) | — | 10.325 | — | 2.314 |
| PyTorch (cdist + scatter) | — | 139.713 | — | 0.102 |
| scikit-learn (KMeans, 1 iter) | — | 30.514 | — | 0.064 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.43/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.671 | Not run on this backend | 0.533 | — |
| Parakeet (Biotite sequences to score) | 11.604 | 2.360 | 0.727 | 0.376 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.466 | — | 0.276 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.954 | — | 0.718 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.610 | — | 0.574 |
| Biopython (C PairwiseAligner) | — | 13.200 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.328 | — | 0.023 |
| parasail (C SIMD) | — | 9.580 | — | 0.010 |
| Numba (parallel) | — | 6.000 | — | 1.177 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.571 | Not run on this backend | 0.653 | — |
| Parakeet (list[str] to result) | 2.181 | 0.748 | 0.635 | 0.223 |
| Parakeet (pandas Arrow strings to result) | 2.219 | 0.680 | 0.375 | 0.219 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.315 | — | 0.441 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.707 | — | 0.174 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.751 | — | 0.167 |
| edlib (C++ Myers) | — | 6.245 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.773 | — | 0.005 |
| Numba (parallel) | — | 0.143 | — | 1.843 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.210 | Not run on this backend | 1.090 | — |
| PyTorch (torch.compile float32) | 0.861 | — | 3.138 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.356 | — | 0.906 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.842 | — | 0.316 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.447 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 291.887 | — | 0.290 |
| Numba (parallel) | — | 1.402 | — | 0.699 |
| SciPy (cdist jaccard) | — | 7,796.537 | — | 7.793 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.584 | Not run on this backend | 5.356 | — |
| Parakeet (comprehension) | 0.648 | Not run on this backend | 5.128 | — |
| Parakeet (Biotite atoms to result) | 2.285 | Not run on this backend | 5.087 | — |
| PyTorch (batched SVD) | 2.083 | 6.364 | 0.909 | 0.013 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.433 | — | 2.517 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.468 | — | 2.234 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.647 | — | 1.591 |
| NumPy (batched SVD) | — | 25.015 | — | 0.028 |
| Biotite (batched f32) | — | 23.247 | — | 0.025 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.195 | — | 2.508 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.437 | Not run on this backend | 0.308 | — |
| PyTorch (scatter_add) | 0.964 | — | 0.026 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 4.672 | — | 0.213 |
| Parakeet (scatter, 1T) | Not run on this backend | 40.313 | — | 0.177 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.498 | — | 0.160 |
| NumPy (6× bincount) | — | 49.712 | — | 0.054 |
| Numba (1T) | — | 20.596 | — | 0.225 |
| Numba (parallel) | — | 13.006 | — | 1.772 |
| PyTorch (scatter) | — | 20.704 | — | 0.017 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.135 | 0.684 | 0.528 | 0.266 |
| Parakeet (par.parfor) | 0.139 | 0.461 | 0.391 | 0.210 |
| Parakeet (NumPy) | 0.312 | 1.097 | 2.013 | 1.094 |
| Parakeet (Biotite atoms to result) | 2.776 | Not run on this backend | 2.298 | — |
| PyTorch (torch.compile) | 0.156 | — | 2.036 | — |
| JAX (jit) | 0.195 | — | 0.432 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.239 | — | 0.210 |
| NumPy (broadcast) | — | 37.400 | — | 0.049 |
| Biotite (dihedral) | — | 38.154 | — | 0.039 |
| Numba (parallel) | — | 0.361 | — | 0.820 |
| PyTorch (vectorized) | — | 7.344 | — | 0.009 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 1.613 | — | 1.186 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.942 | Not run on this backend | 0.579 | — |
| Parakeet (filter_pairs) | 1.904 | Not run on this backend | 0.606 | — |
| Parakeet (Biotite atoms to result) | 4.215 | 2.291 | 0.508 | 0.264 |
| PyTorch (cdist + nonzero) | 1.067 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.759 | — | 0.778 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.021 | — | 0.222 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.846 | — | 0.210 |
| Parakeet (loop, 1T) | Not run on this backend | 18.319 | — | 0.205 |
| SciPy (cKDTree.query_pairs) | — | 5.340 | — | 0.006 |
| Biotite (CellList) | — | 6.692 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.227 | — | 0.984 |
| SciPy (cdist full matrix) | — | 108.285 | — | 0.111 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 167.286 | 73.398 | 0.973 | 0.462 |
| Parakeet (FASTQ text pairs to result) | 207.634 | 83.911 | 0.917 | 0.431 |
| Parakeet (read comprehension) | Not run on this backend | 78.810 | — | 0.544 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 436.376 | — | 0.814 |
| Numba (parallel rolling) | — | 594.216 | — | 3.224 |
| Biotite (KmerAlphabet) | — | 4,296.313 | — | 4.360 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.439 | Not run on this backend | 1.053 | — |
| Parakeet (list[str] to result) | 8.178 | 1.653 | 0.305 | 0.136 |
| Parakeet (packed, multicore) | Not run on this backend | 0.570 | — | 0.476 |
| Parakeet (packed, 1T) | Not run on this backend | 9.987 | — | 0.398 |
| Numba (same unitig scoring, parallel) | — | 0.581 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.150 | Not run on this backend | 1.065 | — |
| Parakeet (list[str] to abundance) | 29.724 | 19.165 | 1.086 | 0.672 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.834 | — | 0.640 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 117.312 | — | 0.640 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 77.932 | — | 0.562 |
| Numba (parallel EC + EM) | — | 9.777 | — | 4.039 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.109 | 1.750 | 2.732 | 1.123 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.730 | — | 1.445 |
| Parakeet (1T) | Not run on this backend | 21.889 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.993 | — | 10.395 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,880.129 | — | 1.888 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.692 | 0.989 | 1.403 | 0.649 |
| Parakeet (pandas, dense keys) | 2.707 | 1.121 | 0.742 | 0.479 |
| Parakeet (SeriesGroupBy .agg) | 2.708 | 1.152 | 0.556 | 0.375 |
| Parakeet (pandas, dynamic keys) | 4.396 | 1.840 | 1.459 | 0.638 |
| Parakeet (direct pd.DataFrame) | 4.989 | 2.255 | 0.874 | 0.554 |
| pandas (eager) | — | 14.251 | — | 0.021 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.921 | 2.273 | 1.688 | 0.912 |
| Parakeet (direct pd.DataFrame) | 6.663 | 2.739 | 1.213 | 0.914 |
| pandas (eager) | — | 26.260 | — | 0.028 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.646 | 1.454 | 1.170 | 0.592 |
| Parakeet (direct pd.DataFrame) | 9.939 | 2.884 | 1.121 | 0.585 |
| pandas (eager) | — | 8.285 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.611 | 1.230 | 0.510 | 0.164 |
| Parakeet (direct pd.DataFrame) | 3.442 | 1.838 | 0.406 | 0.164 |
| pandas (eager) | — | 4.865 | — | 0.005 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.538 | 1.768 | 1.160 | 0.500 |
| Parakeet (direct pd.Series) | 4.663 | 1.892 | 0.670 | 0.443 |
| pandas (eager) | — | 21.680 | — | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.288 | 4.230 | 1.115 | 0.267 |
| Parakeet (direct pd.Series) | 8.381 | 4.343 | 0.584 | 0.267 |
| pandas (eager) | — | 32.944 | — | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.592 | 0.707 | 0.369 | 0.198 |
| Parakeet (direct pd.Series Arrow) | 2.900 | 0.925 | 0.245 | 0.199 |
| pandas (eager, object str) | — | 17.802 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.303 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.267 | 4.549 | 0.536 | 0.299 |
| Parakeet (direct pd.Series Float64) | 10.351 | 5.034 | 0.392 | 0.299 |
| pandas (eager) | — | 22.578 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.257 | 1.266 | 0.335 | 0.208 |
| Parakeet (direct pd.DataFrame) | 3.172 | 1.599 | 0.231 | 0.208 |
| pandas (eager) | — | 18.721 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.721 | 0.163 | 0.231 | 0.134 |
| Python class + NumPy (eager) | — | 2.695 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.087 | 1.858 | 0.200 | 0.195 |
| Parakeet (Alphabet LUT) | 3.189 | 0.573 | 0.191 | 0.108 |
| Parakeet (loop) | 2.603 | Not run on this backend | 0.199 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.200 | — | 0.145 |
| NumPy (broadcast) | — | 6.952 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.852 | 0.290 | 1.554 | 0.878 |
| pandas (eager) | — | 0.358 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.864 | 0.472 | 0.269 | 0.155 |
| pandas (eager) | — | 1.319 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.127 | 0.901 | 0.327 | 0.153 |
| pandas (eager) | — | 5.723 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.425 | 0.657 | 0.528 | 0.378 |
| pandas (eager) | — | 3.082 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.210 | 0.511 |
| Parakeet (comprehension) | 0.194 | 0.295 |
| Parakeet (par.* combinators) | 0.230 | 0.297 |
| Parakeet (par.map) | 0.191 | 0.294 |
| Parakeet (for loop) | 0.186 | 0.301 |
| Numba (parallel) | 0.087 | 0.890 |
| Faiss (IndexFlatL2) | 0.048 | 0.001 |
| SciPy (cKDTree) | 2.397 | 0.003 |
| scikit-learn (brute) | 3.494 | 0.011 |
| PyKeOps | 0.065 | 3.844 |
| PyTorch (cdist) | 67.912 | 0.072 |
| NumPy | 7.225 | 0.009 |
| JAX jit (blocked GEMM) | 1.309 | 0.104 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.044 | 0.848 |
| Parakeet (par.nn helpers) | 1.032 | 0.631 |
| Parakeet (comprehension) | 1.042 | 0.743 |
| Parakeet (par.* combinators) | 1.035 | 0.705 |
| Parakeet (for loop) | 0.601 | 0.208 |
| Numba (parallel) | 0.086 | 1.150 |
| PyKeOps | 0.159 | 3.851 |
| SciPy (cdist) | 1.309 | 0.004 |
| PyTorch (cdist) | 82.986 | 0.109 |
| NumPy | 8.020 | 0.009 |
| JAX jit (blocked GEMM) | 0.516 | 0.054 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.917 | 0.033 |
| Parakeet (comprehension) | 0.874 | 0.002 |
| Parakeet (par.* combinators) | 0.875 | 0.002 |
| Parakeet (par.map) | 0.875 | 0.001 |
| Parakeet (for loop) | 0.870 | 0.001 |
| Numba (parallel) | 3.420 | 0.003 |
| Faiss (IndexFlatL2) | 0.657 | 0.007 |
| SciPy (cKDTree) | 9.218 | 0.012 |
| scikit-learn (brute) | 105.524 | 0.112 |
| PyKeOps | 5.997 | 0.007 |
| PyTorch (cdist) | 82.307 | 0.078 |
| NumPy | 306.933 | 0.312 |
| JAX jit (blocked GEMM) | 3.300 | 0.063 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.345 | 0.004 |
| Parakeet (par.nn helpers) | 3.236 | 0.004 |
| Parakeet (comprehension) | 3.252 | 0.004 |
| Parakeet (par.* combinators) | 3.290 | 0.004 |
| Parakeet (for loop) | 4.197 | 0.005 |
| Numba (parallel) | 4.831 | 0.011 |
| PyKeOps | 4.583 | 0.006 |
| SciPy (cdist) | 75.056 | 0.085 |
| PyTorch (cdist) | 109.417 | 0.152 |
| NumPy | 330.782 | 0.335 |
| JAX jit (blocked GEMM) | 4.717 | 0.095 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.110 | 0.611 |
| Parakeet (par.nn helpers) | 1.388 | 0.604 |
| Parakeet (par.* combinators) | 1.351 | 0.750 |
| PyTorch SDPA | 163.135 | 0.666 |
| NumPy | 5.016 | 0.049 |
| JAX jit (causal SDPA) | 1.526 | 0.097 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.654 | 0.401 |
| Parakeet (par.nn helpers) | 1.642 | 0.404 |
| Parakeet (par.* combinators) | 1.645 | 0.518 |
| PyTorch (cross_entropy) | 0.158 | 0.009 |
| NumPy | 2.363 | 0.004 |
| JAX jit (blocked logsumexp) | 2.169 | 0.115 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.466 | 0.254 |
| Parakeet (comprehension) | 0.461 | 0.240 |
| Parakeet (NumPy broadcast) | 0.461 | 0.249 |
| Parakeet (for loop) | 0.468 | 0.243 |
| Numba (parallel) | 0.135 | 1.535 |
| Numba (serial) | 0.294 | 0.307 |
| PyTorch (scatter_add) | 0.514 | 0.001 |
| NumPy | 0.746 | 0.001 |
| JAX jit (segment sum) | 0.425 | 0.059 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.43 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`213bd8ee50af`](https://github.com/iskandr/parakeet/commit/213bd8ee50afcc8cf47fc08365f19474a2b341a5).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.43/benchmarks)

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
| Parakeet (planned) | 0.151 | 0.468 | 0.868 | 0.316 |
| Parakeet (source order) | 0.143 | 0.438 | 0.355 | 0.130 |
| JAX jit (factored) | 0.128 | 0.538 | 0.198 | 0.157 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.121 | 0.409 | 0.629 | 0.222 |
| Parakeet (source order) | 0.891 | 0.216 | 0.488 | 0.116 |
| JAX jit (factored) | 0.126 | 0.099 | 0.144 | 0.039 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.129 | 0.316 | 0.634 | 0.150 |
| Parakeet (source order) | 0.719 | 0.324 | 0.542 | 0.134 |
| JAX jit (factored) | 0.124 | 0.286 | 0.141 | 0.052 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.231 | 0.544 | 1.224 | 0.142 |
| Parakeet (separate projections) | 0.232 | 0.538 | 1.796 | 0.126 |
| JAX jit (factored) | 0.266 | 1.425 | 5.973 | 0.067 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.125 | Not run on this backend | 0.367 | — |
| Parakeet (NVRTC) | 0.126 | Not run on this backend | 0.112 | — |
| JAX jit | 0.179 | 0.210 | 0.103 | 0.013 |
| Parakeet (CPU) | Not run on this backend | 0.256 | — | 0.254 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.441 | 2.054 | 0.923 | 0.560 |
| JAX jit (sorted segment reductions) | 0.451 | 5.117 | 0.327 | 0.201 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.372 | 1.700 | 0.387 | 0.283 |
| JAX jit (rolling hyperplane JVP) | 2.670 | 4.598 | 0.149 | 0.195 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.474 | 1.698 | 0.615 | 0.522 |
| JAX jit (rolling hyperplanes) | 3.291 | 1.657 | 0.156 | 0.143 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.016 | 0.335 | 0.571 | 0.414 |
| Parakeet (Arrow input) | 1.736 | 0.672 | 0.435 | 0.256 |
| pandas Categorical | — | 0.084 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.130 | 0.171 | 0.206 | 0.102 |
| JAX jit (static dictionary) | 0.129 | 0.089 | 0.200 | 0.130 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.219 | 0.564 | 0.421 | 0.313 |
| JAX jit (packed gather) | 0.157 | 0.275 | 0.100 | 0.053 |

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
| Parakeet | 0.512 | 1.258 | 2.510 | 0.290 |
| PyTorch matmul | 0.044 | 42.980 | 0.000 | 0.043 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.475 | 0.611 | 1.779 | 0.556 |
| PyTorch matmul | 0.073 | 9.918 | 0.000 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.489 | 0.956 | 2.429 | 0.208 |
| PyTorch matmul | 0.037 | 0.172 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.509 | 0.521 | 1.606 | 0.403 |
| PyTorch matmul | 0.071 | 0.087 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.729 | 1.270 | 0.006 | 0.361 |
| PyTorch eager | 0.499 | 1.332 | 0.001 | 0.001 |
| torch.compile | 0.562 | 0.432 | 1.514 | 1.730 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.222 | 16.931 | 9.787 | 5.019 |
| PyTorch eager | 6.485 | 10.589 | 0.007 | 0.055 |
| torch.compile | 2.916 | 6.462 | 11.161 | 5.206 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.501 | 0.789 | 3.434 | 0.730 |
| PyTorch eager | 0.070 | 23.995 | 0.101 | 0.026 |
| torch.compile | 0.190 | 0.165 | 6.236 | 14.029 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.572 | 1.181 | 3.446 | 0.590 |
| xarray with CuPy | 0.700 | — | 0.378 | — |
| xarray with NumPy | — | 5.425 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.815 | 1.111 | 0.679 | 0.446 |
| xarray with CuPy | 1.019 | — | 0.154 | — |
| xarray with NumPy | — | 7.747 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.273 | 0.977 | 0.493 | 0.269 |
| CuPy sparse | 0.764 | — | 10.265 | — |
| SciPy sparse | — | 6.263 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.297 | 0.535 | 0.558 | 0.323 |
| CuPy | 2.181 | — | 7.128 | — |
| Parakeet (Arrow batch to result) | 2.170 | 1.186 | 0.003 | 0.001 |
| NumPy | — | 0.652 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.369 | 5.052 | 3.987 | 0.728 |
| CuPy | 1.185 | — | 1.210 | — |
| NumPy | — | 3.507 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.642 | 0.339 | 2.268 | 0.736 |
| CuPy | 1.088 | — | 1.927 | — |
| NumPy | — | 2.241 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.385 | 0.480 | 0.773 | 0.674 |
| CuPy | 0.646 | — | 1.240 | — |
| NumPy | — | 0.674 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.238 | 0.422 | 1.291 | 0.475 |
| CuPy | 0.383 | — | 0.352 | — |
| NumPy | — | 0.471 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.399 | 0.730 | 1.006 | 0.798 |
| CuPy | 1.100 | — | 0.110 | — |
| NumPy | — | 1.239 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.248 | 0.161 | 1.084 | 0.248 |
| CuPy | 0.163 | — | 0.288 | — |
| NumPy | — | 0.437 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.351 | 0.030 | 0.238 | 0.116 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.553 | 7.696 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.586 | 4.902 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.43/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.242 | 0.406 | 0.597 | 0.385 |
| JAX ragged_dot | 0.232 | 2.707 | 3.592 | 0.067 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.219 | 0.183 | 0.249 | 0.153 |
| CuPy | 0.537 | — | 0.670 | — |
| NumPy | — | 1.470 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.212 | 0.173 | 0.220 | 0.122 |
| CuPy | 0.310 | — | 0.206 | — |
| NumPy | — | 0.693 | — | 0.001 |

<!-- end measurements -->
