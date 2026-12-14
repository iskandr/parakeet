# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.24 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.24) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.688 | 435.470 | 1.167 | 1.459 |
| Parakeet (comprehension) | 29.654 | 451.085 | 0.346 | 0.867 |
| Parakeet (par.* combinators) | 31.565 | 383.648 | 0.819 | 0.857 |
| Parakeet (par.map) | 29.711 | 452.055 | 0.304 | 0.937 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.362 | — | 0.240 | — |
| torch.compile | 17.915 | — | 6.030 | — |
| torch.compile (broadcast) | 75.538 | — | 6.939 | — |
| JAX jit | 130.652 | — | 0.372 | — |
| JAX jit (blocked GEMM) | 24.535 | 877.365 | 2.398 | 1.479 |
| Faiss (IndexFlatL2) | 18.264 | 2,392.746 | 0.100 | 2.882 |
| PyKeOps | 42.897 | 1,287.015 | 0.206 | 8.267 |
| Numba (parallel) | — | 1,710.651 | — | 3.232 |
| SciPy (cKDTree) | — | 3,081.964 | — | 3.431 |
| scikit-learn (brute) | — | 10,754.982 | — | 10.636 |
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
| Parakeet (NumPy style) · untiled | 8.879 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.485 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.939 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.525 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.198 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.536 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.200 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.573 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.484 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.891 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.600 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.864 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.430 | 2,518.114 | 1.925 | 3.017 |
| Parakeet (par.nn helpers) | 68.468 | 2,585.348 | 0.369 | 2.866 |
| Parakeet (comprehension) | 68.418 | 2,557.786 | 1.013 | 2.898 |
| Parakeet (par.* combinators) | 68.388 | 2,554.932 | 0.371 | 2.875 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.829 | — | 0.091 | — |
| torch.compile | 34.926 | — | 4.072 | — |
| torch.compile (broadcast) | 92.900 | — | 3.441 | — |
| JAX jit | 148.509 | — | 5.792 | — |
| JAX jit (blocked GEMM) | 49.013 | 6,160.539 | 1.425 | 6.196 |
| PyKeOps | 46.465 | 2,500.939 | 0.143 | 9.348 |
| Numba (parallel) | — | 2,443.372 | — | 4.588 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 23.775 | 566.786 | 2.741 | 1.344 |
| Parakeet (par.nn helpers) | 20.016 | 590.514 | 0.282 | 1.326 |
| Parakeet (par.* combinators) | 15.379 | 577.355 | 2.658 | 1.518 |
| CuPy | 123.031 | — | 5.043 | — |
| PyTorch SDPA | 12.969 | 124,770.452 | 0.193 | 125.657 |
| torch.compile | 13.186 | — | 0.135 | — |
| JAX jit | 22.347 | — | 3.154 | — |
| JAX jit (causal SDPA) | 22.369 | 2,356.435 | 0.561 | 2.359 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.484 | 23.073 | 0.462 | 0.395 |
| Parakeet (comprehension) | 13.413 | 20.946 | 0.394 | 0.391 |
| Parakeet (NumPy broadcast) | 13.384 | 20.014 | 0.298 | 0.384 |
| Parakeet (for loop) | 13.397 | 17.598 | 0.329 | 0.375 |
| CuPy | 26.358 | — | 0.904 | — |
| PyTorch (scatter_add) | 26.329 | 74.754 | 0.090 | 0.089 |
| torch.compile | 13.224 | — | 1.135 | — |
| JAX jit | 13.106 | — | 0.182 | — |
| JAX jit (segment sum) | 25.280 | 73.169 | 0.153 | 0.193 |
| Numba (parallel) | — | 10.648 | — | 3.564 |
| Numba (serial) | — | 47.797 | — | 0.519 |
| NumPy | — | 126.432 | — | 0.128 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 113.885 | Not run on this backend | 1.539 | — |
| Parakeet (BFS->DFS, CUDA) | 118.955 | Not run on this backend | 1.275 | — |
| XGBoost (CUDA hist, 1 tree) | 12.580 | — | 0.137 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.302 | — | 1.041 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 13.060 | — | 1.074 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.396 | — | 0.922 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.161 | — | 1.260 |
| scikit-learn (HistGB) | — | 71.750 | — | 0.105 |
| LightGBM (1 tree) | — | 4.473 | — | 0.037 |
| XGBoost (hist, 1 tree) | — | 3.255 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 69.739 | Not run on this backend | 0.073 | — |
| Parakeet (BFS->DFS, CUDA) | 75.725 | Not run on this backend | 0.078 | — |
| XGBoost (CUDA hist, 1 tree) | 11.438 | — | 0.009 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.357 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.272 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.285 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.778 | — | 0.006 |
| scikit-learn (HistGB) | — | 61.047 | — | 0.069 |
| LightGBM (1 tree) | — | 8.095 | — | 0.028 |
| XGBoost (hist, 1 tree) | — | 3.053 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.684 | 3,155.396 | 2.324 | 3.730 |
| Parakeet (par.nn helpers) | 37.687 | 3,833.081 | 0.272 | 3.446 |
| Parakeet (par.* combinators) | 37.466 | 2,983.299 | 0.605 | 3.741 |
| CuPy | 74.986 | — | 0.645 | — |
| PyTorch (cross_entropy) | 21.385 | 1,036.274 | 0.035 | 1.087 |
| torch.compile | 12.530 | — | 2.116 | — |
| JAX jit | 15.218 | — | 4.387 | — |
| JAX jit (blocked logsumexp) | 21.684 | 2,760.149 | 0.820 | 2.712 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.647 | 47.060 | 0.553 | 0.174 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.143 | 34.894 | 8.064 | 10.027 | 4.9e-08 | 1e-07 | 125 |
| Parakeet par.nn.Module FP32 | 2.208 | 27.823 | 4.872 | 8.310 | 4.4e-08 | 1.1e-07 | 102 |
| Parakeet NumPy functional TF32 | 2.438 | Not run on this backend | 9.474 | — | 7.5e-05 | — | 115 |
| Parakeet par.nn.Module TF32 | 1.964 | Not run on this backend | 6.842 | — | 7.5e-05 | — | 104 |
| torch.compile FP32 | 3.138 | 33.980 | 12.888 | 29.165 | 7.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.149 | — | 5.175 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.221 | — | 8.436 | — | 7e-05 | — | — |
| JAX jit FP32 | 3.547 | 31.409 | 17.111 | 1.315 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.938 | — | 5.681 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.130 | 209.896 | 0.042 | 0.513 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.030 | 394.011 | 9.583 | 16.071 | 1.5e-07 | 2.1e-07 | 198 |
| Parakeet par.nn.Module FP32 | 12.903 | 416.296 | 6.798 | 14.635 | 1.5e-07 | 2.1e-07 | 179 |
| Parakeet NumPy functional TF32 | 6.617 | Not run on this backend | 9.449 | — | 7.9e-05 | — | 210 |
| Parakeet par.nn.Module TF32 | 6.039 | Not run on this backend | 7.152 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.359 | 210.040 | 10.809 | 13.666 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.146 | — | 8.489 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.179 | — | 8.627 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.130 | 261.159 | 30.960 | 1.280 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.616 | — | 7.368 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.963 | 1,117.145 | 0.089 | 1.599 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 54.219 | 1,697.834 | 9.642 | 28.010 | 1.9e-07 | 1.2e-07 | 299 |
| Parakeet par.nn.Module FP32 | 52.792 | 1,488.724 | 8.948 | 29.481 | 1.8e-07 | 1.3e-07 | 272 |
| Parakeet NumPy functional TF32 | 23.164 | Not run on this backend | 9.555 | — | 8.1e-05 (4 outlier leaves) | — | 293 |
| Parakeet par.nn.Module TF32 | 21.624 | Not run on this backend | 8.759 | — | 8.2e-05 (5 outlier leaves) | — | 266 |
| torch.compile FP32 | 44.261 | 996.278 | 14.570 | 18.461 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.090 | — | 11.664 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.537 | — | 11.225 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.406 | 1,294.629 | 29.693 | 2.480 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.347 | — | 8.478 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.24/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.900 | 0.645 |
| Parakeet TF32 PTX | 7.070 | 16.578 |
| Parakeet TF32 NVRTC | 7.199 | 13.293 |
| Parakeet TF32 nvcc | 6.258 | 13.206 |
| torch.compile FP32 | 10.002 | 2.043 |
| torch.compile TF32 | 5.132 | 0.662 |
| torch.compile SDPA TF32 | 5.149 | 0.622 |
| JAX jit FP32 | 11.004 | 28.051 |
| JAX jit TF32 | 6.880 | 7.236 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.439 | 2,400.819 | 0.566 | 7.576 |
| Parakeet (2D comprehension) | 24.317 | 2,503.469 | 0.327 | 2.608 |
| PyTorch (CUDA eager) | 301.688 | — | 0.419 | — |
| PyTorch (CUDA torch.compile) | 19.834 | — | 99.987 | — |
| JAX (CUDA jit) | 28.947 | — | 6.149 | — |
| Numba (parallel) | — | 1,198.827 | — | 2.373 |
| PyTorch (shifted stencil) | — | 18,052.531 | — | 17.888 |
| JAX (jit shifted stencil) | — | 2,605.374 | — | 3.408 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 28.288 | 1,415.991 | 2.524 | 2.411 |
| Parakeet (online parfor, O(N) mem) | 850.464 | 1,943.464 | 1.339 | 3.192 |
| PyTorch (CUDA eager) | 46.385 | — | 0.291 | — |
| PyTorch (CUDA torch.compile) | 16.102 | — | 25.782 | — |
| JAX (CUDA jit) | 12.411 | — | 3.464 | — |
| SciPy (cdist + logsumexp) | — | 23,635.916 | — | 24.904 |
| Numba (parallel online) | — | 1,062.140 | — | 3.352 |
| PyTorch (cdist + logsumexp) | — | 3,343.806 | — | 2.907 |
| JAX (jit + logsumexp) | — | 1,930.756 | — | 1.809 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.724 | 697.159 | 0.268 | 0.902 |
| Parakeet (NumPy vectorized) | 10.250 | 738.604 | 0.545 | 1.211 |
| PyTorch (CUDA eager) | 870.978 | — | 0.872 | — |
| JAX (CUDA jit) | 34.614 | — | 0.206 | — |
| NumPy (vectorized RK4) | — | 36,259.699 | — | 34.942 |
| Numba (parallel) | — | 625.522 | — | 1.244 |
| PyTorch (vectorized RK4) | — | 11,912.529 | — | 10.575 |
| JAX (jit + fori_loop) | — | 5,194.407 | — | 7.018 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 815.717 | 996.940 | 1.444 | 1.552 |
| Parakeet (par.value_and_grad) | 67.324 | 4,315.880 | 0.785 | 3.382 |
| Parakeet (closed-form grad) | 67.343 | 3,171.286 | 0.669 | 5.127 |
| PyTorch (CUDA autograd) | 35.149 | — | 0.167 | — |
| JAX (CUDA jit + value_and_grad) | 31.244 | — | 0.407 | — |
| NumPy (vectorized GD) | — | 2,800.292 | — | 2.854 |
| Numba (parallel) | — | 141.492 | — | 1.790 |
| PyTorch (autograd GD) | — | 7,574.746 | — | 6.311 |
| JAX (jit + value_and_grad) | — | 5,483.420 | — | 5.445 |
| scikit-learn (L-BFGS solver) | — | 915.855 | — | 0.985 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.408 | 26.698 | 0.316 | 0.912 |
| JAX (sorted segment sum) | 6.688 | — | 0.162 | — |
| Parakeet (comprehension) | Not run on this backend | 24.097 | — | 0.369 |
| Parakeet (loop, 1T) | Not run on this backend | 24.961 | — | 0.393 |
| SciPy (scipy.sparse CSR) | — | 64.706 | — | 0.073 |
| Numba (parallel) | — | 17.924 | — | 1.463 |
| PyTorch (sparse CSR mm) | — | 26.733 | — | 0.085 |
| JAX (jit segment_sum) | — | 205.291 | — | 0.494 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.206 | 1.709 | 0.354 | 0.320 |
| JAX (batched anti-diagonals) | 4.186 | — | 0.145 | — |
| Parakeet (loop, 1T) | Not run on this backend | 34.982 | — | 0.323 |
| Numba (parallel) | — | 1.019 | — | 1.273 |
| NumPy (anti-diagonal batched) | — | 1,148.092 | — | 1.195 |
| PyTorch (anti-diagonal batched) | — | 211.733 | — | 0.222 |
| JAX (vmap + lax.scan) | — | 62.877 | — | 0.518 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.323 | 2.687 | 0.397 | 0.377 |
| JAX (jit + lax.scan) | 3.569 | 36.094 | 0.142 | 0.267 |
| NumPy (batched vectorized) | — | 413.681 | — | 0.450 |
| Numba (parallel) | — | 1.958 | — | 1.837 |
| PyTorch (batched vectorized) | — | 86.874 | — | 0.095 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.247 | 4.505 | 0.509 | 2.330 |
| Parakeet (par.map) | 0.234 | Not run on this backend | 0.275 | — |
| Parakeet (comprehension) | 0.244 | 4.892 | 0.249 | 0.212 |
| PyTorch (torch.compile) | 0.142 | — | 3.027 | — |
| PyTorch (eager) | 0.666 | — | 0.062 | — |
| JAX (jit) | 0.352 | — | 0.184 | — |
| Parakeet (par operators) | Not run on this backend | 4.404 | — | 0.227 |
| Parakeet (loop, 1T) | Not run on this backend | 4.493 | — | 0.218 |
| NumPy (broadcast) | — | 124.848 | — | 0.153 |
| Numba (parallel) | — | 2.065 | — | 1.024 |
| Numba (1T) | — | 89.574 | — | 0.337 |
| PyTorch (CPU) | — | 1,302.942 | — | 1.504 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.185 | Not run on this backend | 0.230 | — |
| Parakeet (comprehension) | 0.185 | 3.810 | 0.267 | 0.238 |
| JAX (jit) | 4.244 | — | 0.145 | — |
| Parakeet (par operators) | Not run on this backend | 3.570 | — | 0.201 |
| Parakeet (loop, 1T) | Not run on this backend | 94.673 | — | 0.286 |
| NumPy (vectorized) | — | 1,216.254 | — | 0.809 |
| Numba (parallel) | — | 6.260 | — | 0.630 |
| Numba (1T) | — | 87.428 | — | 0.293 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.404 | Not run on this backend | 0.466 | — |
| Parakeet (NumPy) | 0.407 | 1.156 | 0.459 | 0.233 |
| Parakeet (comprehension) | 0.406 | 1.122 | 0.459 | 0.256 |
| PyTorch (torch.compile) | 0.493 | — | 1.243 | — |
| JAX (jit) | 0.510 | — | 1.624 | — |
| Parakeet (par operators) | Not run on this backend | 1.185 | — | 0.235 |
| Parakeet (loop, 1T) | Not run on this backend | 19.545 | — | 0.312 |
| NumPy (broadcast) | — | 979.150 | — | 0.974 |
| Numba (parallel) | — | 1.867 | — | 0.528 |
| PyTorch (broadcast) | — | 352.746 | — | 0.327 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.509 | 10.242 | 0.364 | 0.368 |
| Parakeet (par.parfor) | 0.503 | Not run on this backend | 0.303 | — |
| Parakeet (comprehension) | 0.694 | 19.632 | 0.412 | 0.365 |
| PyTorch (torch.compile) | 0.332 | — | 4.539 | — |
| JAX (jit) | 2.171 | — | 0.104 | — |
| Parakeet (par operators) | Not run on this backend | 12.765 | — | 0.308 |
| Parakeet (loop, 1T) | Not run on this backend | 16.837 | — | 0.300 |
| NumPy (slicing) | — | 24.714 | — | 0.027 |
| Numba (parallel) | — | 2.226 | — | 0.515 |
| PyTorch (conv2d) | — | 50.785 | — | 0.100 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.260 | Not run on this backend | 0.428 | — |
| JAX (associative_scan) | 0.878 | — | 1.496 | — |
| Parakeet (parallel scan) | Not run on this backend | 16.946 | — | 0.285 |
| Parakeet (SciPy lfilter) | Not run on this backend | 16.926 | — | 0.351 |
| Parakeet (1T) | Not run on this backend | 32.934 | — | 0.208 |
| SciPy (lfilter) | — | 66.379 | — | 0.066 |
| Numba (1T) | — | 26.527 | — | 0.151 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.474 | 13.928 | 0.863 | 0.536 |
| Parakeet (comprehension) | 1.482 | 14.100 | 0.714 | 0.534 |
| PyTorch (torch.compile) | 0.450 | — | 2.257 | — |
| JAX (jit) | 0.855 | — | 0.465 | — |
| Parakeet (loop, 1T) | Not run on this backend | 90.917 | — | 0.413 |
| NumPy (matmul + add.at) | — | 143.105 | — | 0.134 |
| Numba (parallel) | — | 9.117 | — | 3.203 |
| PyTorch (cdist + scatter) | — | 272.443 | — | 0.307 |
| scikit-learn (KMeans, 1 iter) | — | 55.141 | — | 0.100 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.24/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.386 | Not run on this backend | 0.546 | — |
| Parakeet (Biotite sequences to score) | 15.459 | 4.282 | 0.773 | 0.565 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.971 | — | 0.360 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.508 | — | 0.563 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.972 | — | 0.619 |
| Biopython (C PairwiseAligner) | — | 15.399 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.421 | — | 0.026 |
| parasail (C SIMD) | — | 12.921 | — | 0.014 |
| Numba (parallel) | — | 0.394 | — | 1.353 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.968 | Not run on this backend | 0.814 | — |
| Parakeet (list[str] to result) | 4.410 | 2.215 | 0.619 | 0.344 |
| Parakeet (pandas Arrow strings to result) | 4.172 | 1.556 | 0.360 | 0.355 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.729 | — | 0.786 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.749 | — | 0.292 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.270 | — | 0.267 |
| edlib (C++ Myers) | — | 7.247 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.068 | — | 0.005 |
| Numba (parallel) | — | 0.161 | — | 2.634 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.322 | Not run on this backend | 1.519 | — |
| PyTorch (torch.compile float32) | 0.763 | — | 2.892 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 29.357 | — | 2.577 |
| Parakeet (tiled, 1T) | Not run on this backend | 55.730 | — | 0.476 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.849 | — | 0.250 |
| RDKit (C++ BulkTanimoto) | — | 309.480 | — | 0.315 |
| Numba (parallel) | — | 1.749 | — | 0.838 |
| SciPy (cdist jaccard) | — | 7,945.763 | — | 7.863 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.852 | Not run on this backend | 4.356 | — |
| Parakeet (comprehension) | 0.886 | Not run on this backend | 4.381 | — |
| Parakeet (Biotite atoms to result) | 1.687 | Not run on this backend | 4.243 | — |
| PyTorch (batched SVD) | 1.785 | 7.411 | 0.747 | 0.070 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.273 | — | 3.257 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.008 | — | 2.893 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.573 | — | 2.440 |
| NumPy (batched SVD) | — | 27.818 | — | 0.029 |
| Biotite (batched f32) | — | 27.751 | — | 0.031 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.117 | — | 3.483 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.406 | Not run on this backend | 0.277 | — |
| PyTorch (scatter_add) | 0.868 | — | 0.025 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 24.615 | — | 0.344 |
| Parakeet (scatter, 1T) | Not run on this backend | 22.553 | — | 0.246 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.113 | — | 0.236 |
| NumPy (6× bincount) | — | 39.320 | — | 0.049 |
| Numba (1T) | — | 7.723 | — | 0.275 |
| Numba (parallel) | — | 108.876 | — | 3.473 |
| PyTorch (scatter) | — | 31.630 | — | 0.042 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.185 | 2.387 | 0.617 | 0.733 |
| Parakeet (par.parfor) | 0.185 | 1.325 | 0.362 | 0.576 |
| Parakeet (NumPy) | 0.374 | 7.347 | 1.452 | 1.848 |
| Parakeet (Biotite atoms to result) | 1.634 | Not run on this backend | 4.780 | — |
| PyTorch (torch.compile) | 0.101 | — | 1.814 | — |
| JAX (jit) | 0.304 | — | 0.433 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.384 | — | 0.315 |
| NumPy (broadcast) | — | 36.626 | — | 0.046 |
| Biotite (dihedral) | — | 43.062 | — | 0.043 |
| Numba (parallel) | — | 0.394 | — | 1.026 |
| PyTorch (vectorized) | — | 16.235 | — | 0.065 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 9.782 | — | 5.538 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.686 | Not run on this backend | 0.430 | — |
| Parakeet (filter_pairs) | 3.197 | Not run on this backend | 0.500 | — |
| Parakeet (Biotite atoms to result) | 5.266 | 4.418 | 0.380 | 0.348 |
| PyTorch (cdist + nonzero) | 0.895 | — | 0.041 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.712 | — | 0.955 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.218 | — | 0.320 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.956 | — | 0.295 |
| Parakeet (loop, 1T) | Not run on this backend | 18.322 | — | 0.293 |
| SciPy (cKDTree.query_pairs) | — | 5.929 | — | 0.009 |
| Biotite (CellList) | — | 7.818 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.454 | — | 1.373 |
| SciPy (cdist full matrix) | — | 117.686 | — | 0.116 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 133.112 | 205.203 | 0.700 | 0.845 |
| Parakeet (FASTQ text pairs to result) | 195.931 | 199.809 | 0.734 | 0.635 |
| Parakeet (read comprehension) | Not run on this backend | 212.518 | — | 0.771 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 621.899 | — | 1.087 |
| Numba (parallel rolling) | — | 550.311 | — | 4.356 |
| Biotite (KmerAlphabet) | — | 6,387.257 | — | 12.952 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.763 | Not run on this backend | 0.902 | — |
| Parakeet (list[str] to result) | 7.037 | 4.843 | 0.274 | 0.474 |
| Parakeet (packed, multicore) | Not run on this backend | 1.187 | — | 0.841 |
| Parakeet (packed, 1T) | Not run on this backend | 10.701 | — | 0.614 |
| Numba (same unitig scoring, parallel) | — | 0.390 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 17.025 | Not run on this backend | 0.982 | — |
| Parakeet (list[str] to abundance) | 70.862 | 58.651 | 1.427 | 0.949 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.444 | — | 0.818 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 148.492 | — | 0.792 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.533 | — | 0.697 |
| Numba (parallel EC + EM) | — | 11.327 | — | 5.696 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 18.777 | 4.293 | 2.668 | 1.136 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.499 | — | 1.920 |
| Parakeet (1T) | Not run on this backend | 25.659 | — | 0.031 |
| Numba (parallel, 32T) | — | 12.795 | — | 14.741 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,115.406 | — | 2.133 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.298 | 1.929 | 0.789 | 0.772 |
| Parakeet (pandas, dense keys) | 1.325 | 2.327 | 0.497 | 1.051 |
| Parakeet (SeriesGroupBy .agg) | 1.322 | 2.304 | 0.339 | 0.626 |
| Parakeet (pandas, dynamic keys) | 9.774 | 3.510 | 0.951 | 1.167 |
| Parakeet (direct pd.DataFrame) | 10.282 | 19.179 | 0.656 | 1.148 |
| pandas (eager) | — | 24.879 | — | 0.036 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 52.678 | 78.219 | 1.107 | 1.581 |
| Parakeet (direct pd.DataFrame) | 54.823 | 93.878 | 0.902 | 1.649 |
| pandas (eager) | — | 47.276 | — | 0.047 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 20.890 | 22.671 | 0.860 | 1.367 |
| Parakeet (direct pd.DataFrame) | 23.691 | 24.407 | 0.555 | 0.865 |
| pandas (eager) | — | 8.369 | — | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.984 | 1.757 | 0.380 | 0.372 |
| Parakeet (direct pd.DataFrame) | 1.883 | 2.942 | 0.237 | 0.384 |
| pandas (eager) | — | 5.508 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.405 | 2.111 | 0.591 | 0.963 |
| Parakeet (direct pd.Series) | 7.114 | 2.594 | 0.445 | 0.598 |
| pandas (eager) | — | 22.379 | — | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.905 | 5.416 | 0.583 | 0.599 |
| Parakeet (direct pd.Series) | 14.179 | 5.597 | 0.399 | 0.377 |
| pandas (eager) | — | 43.542 | — | 0.040 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.024 | 1.728 | 0.352 | 0.490 |
| Parakeet (direct pd.Series Arrow) | 1.216 | 2.072 | 0.233 | 0.297 |
| pandas (eager, object str) | — | 18.213 | — | 0.027 |
| pandas (eager, pyarrow str) | — | 18.731 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.159 | 10.029 | 0.450 | 0.680 |
| Parakeet (direct pd.Series Float64) | 12.198 | 13.244 | 0.468 | 0.389 |
| pandas (eager) | — | 27.078 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.248 | 2.670 | 0.285 | 0.360 |
| Parakeet (direct pd.DataFrame) | 1.650 | 3.577 | 0.209 | 0.327 |
| pandas (eager) | — | 21.936 | — | 0.036 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.900 | 0.472 | 0.217 | 0.254 |
| Python class + NumPy (eager) | — | 1.427 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.551 | 2.333 | 0.237 | 0.194 |
| Parakeet (Alphabet LUT) | 1.602 | 1.018 | 0.188 | 0.193 |
| Parakeet (loop) | 1.081 | Not run on this backend | 0.197 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.483 | — | 0.235 |
| NumPy (broadcast) | — | 5.971 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 19.878 | 1.782 | 1.354 | 1.404 |
| pandas (eager) | — | 0.423 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.242 | 0.908 | 0.283 | 0.262 |
| pandas (eager) | — | 0.943 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.894 | 1.782 | 0.342 | 0.310 |
| pandas (eager) | — | 4.774 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.285 | 1.967 | 0.771 | 0.449 |
| pandas (eager) | — | 5.997 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.384 | 0.764 |
| Parakeet (comprehension) | 0.376 | 0.377 |
| Parakeet (par.* combinators) | 0.401 | 0.400 |
| Parakeet (par.map) | 0.408 | 0.391 |
| Parakeet (for loop) | 0.429 | 0.423 |
| Numba (parallel) | 0.050 | 1.104 |
| Faiss (IndexFlatL2) | 0.078 | 0.004 |
| SciPy (cKDTree) | 8.627 | 0.011 |
| scikit-learn (brute) | 1.166 | 0.019 |
| PyKeOps | 0.108 | 6.525 |
| PyTorch (cdist) | 218.190 | 0.314 |
| NumPy | 9.400 | 0.062 |
| JAX jit (blocked GEMM) | 0.559 | 0.211 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.145 | 0.406 |
| Parakeet (par.nn helpers) | 1.172 | 0.284 |
| Parakeet (comprehension) | 1.085 | 0.320 |
| Parakeet (par.* combinators) | 1.149 | 0.285 |
| Parakeet (for loop) | 0.960 | 0.295 |
| Numba (parallel) | 0.118 | 1.847 |
| PyKeOps | 0.224 | 6.530 |
| SciPy (cdist) | 1.673 | 0.012 |
| PyTorch (cdist) | 249.296 | 0.304 |
| NumPy | 10.073 | 0.011 |
| JAX jit (blocked GEMM) | 1.203 | 0.100 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.462 | 0.003 |
| Parakeet (comprehension) | 1.385 | 0.002 |
| Parakeet (par.* combinators) | 1.268 | 0.002 |
| Parakeet (par.map) | 1.329 | 0.002 |
| Parakeet (for loop) | 1.242 | 0.002 |
| Numba (parallel) | 2.930 | 0.003 |
| Faiss (IndexFlatL2) | 0.927 | 0.006 |
| SciPy (cKDTree) | 15.561 | 0.018 |
| scikit-learn (brute) | 18.591 | 0.020 |
| PyKeOps | 2.331 | 0.005 |
| PyTorch (cdist) | 238.279 | 0.279 |
| NumPy | 263.028 | 0.265 |
| JAX jit (blocked GEMM) | 5.142 | 0.097 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.209 | 0.006 |
| Parakeet (par.nn helpers) | 5.098 | 0.006 |
| Parakeet (comprehension) | 5.069 | 0.006 |
| Parakeet (par.* combinators) | 5.044 | 0.006 |
| Parakeet (for loop) | 4.267 | 0.005 |
| Numba (parallel) | 4.094 | 0.005 |
| PyKeOps | 4.357 | 0.006 |
| SciPy (cdist) | 85.769 | 0.082 |
| PyTorch (cdist) | 257.539 | 0.256 |
| NumPy | 295.717 | 0.294 |
| JAX jit (blocked GEMM) | 13.397 | 0.130 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.603 | 0.747 |
| Parakeet (par.nn helpers) | 1.636 | 0.725 |
| Parakeet (par.* combinators) | 1.545 | 0.861 |
| PyTorch SDPA | 663.408 | 0.697 |
| NumPy | 6.973 | 0.029 |
| JAX jit (causal SDPA) | 3.092 | 0.110 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.398 | 0.363 |
| Parakeet (par.nn helpers) | 1.389 | 0.361 |
| Parakeet (par.* combinators) | 1.365 | 0.412 |
| PyTorch (cross_entropy) | 0.448 | 0.005 |
| NumPy | 3.854 | 0.004 |
| JAX jit (blocked logsumexp) | 3.835 | 0.161 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.521 | 0.353 |
| Parakeet (comprehension) | 0.533 | 0.313 |
| Parakeet (NumPy broadcast) | 0.646 | 0.303 |
| Parakeet (for loop) | 0.537 | 0.306 |
| Numba (parallel) | 0.156 | 2.860 |
| Numba (serial) | 0.278 | 0.379 |
| PyTorch (scatter_add) | 0.447 | 0.005 |
| NumPy | 0.745 | 0.001 |
| JAX jit (segment sum) | 0.862 | 0.106 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.24 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`c815397f43fb`](https://github.com/iskandr/parakeet/commit/c815397f43fb259d43fceda7f3210e044c6438f4).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.24/benchmarks)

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
| Parakeet (planned) | 0.158 | 0.566 | 0.851 | 0.589 |
| Parakeet (source order) | 0.160 | 0.504 | 0.315 | 0.187 |
| JAX jit (factored) | 0.333 | 0.865 | 0.201 | 0.121 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.108 | 0.517 | 0.523 | 0.219 |
| Parakeet (source order) | 0.841 | 0.375 | 0.406 | 0.246 |
| JAX jit (factored) | 0.220 | 0.398 | 0.223 | 0.095 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.506 | 0.528 | 0.220 |
| Parakeet (source order) | 0.926 | 0.808 | 0.460 | 0.217 |
| JAX jit (factored) | 0.346 | 0.508 | 0.184 | 0.082 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.224 | 1.255 | 1.049 | 0.215 |
| Parakeet (separate projections) | 0.224 | 1.530 | 1.397 | 0.204 |
| JAX jit (factored) | 0.419 | 7.927 | 4.792 | 0.074 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.120 | Not run on this backend | 0.238 | — |
| Parakeet (NVRTC) | 0.114 | Not run on this backend | 0.201 | — |
| JAX jit | 0.210 | 0.677 | 0.080 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.345 | — | 0.356 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 3.815 | 0.828 | 0.849 |
| JAX jit (sorted segment reductions) | 0.570 | 5.702 | 0.421 | 0.503 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.431 | 2.139 | 0.350 | 0.328 |
| JAX jit (rolling hyperplane JVP) | 3.263 | 7.255 | 0.193 | 0.322 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.511 | 1.746 | 0.593 | 0.697 |
| JAX jit (rolling hyperplanes) | 3.140 | 3.687 | 0.246 | 0.367 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.731 | 1.746 | 0.498 | 0.608 |
| Parakeet (Arrow input) | 3.761 | 9.001 | 0.306 | 0.233 |
| pandas Categorical | — | 0.055 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.109 | 2.152 | 0.209 | 0.169 |
| JAX jit (static dictionary) | 0.241 | 0.339 | 0.086 | 0.106 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.185 | 0.837 | 0.440 | 0.564 |
| JAX jit (packed gather) | 0.256 | 1.108 | 0.114 | 0.110 |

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
| Parakeet | 0.385 | 1.167 | 2.025 | 0.259 |
| PyTorch matmul | 0.047 | 73.286 | 0.194 | 0.076 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.375 | 2.499 | 1.307 | 0.260 |
| PyTorch matmul | 0.071 | 7.240 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.375 | 1.028 | 2.045 | 0.242 |
| PyTorch matmul | 0.048 | 78.018 | 0.164 | 0.079 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.374 | 0.984 | 1.423 | 0.243 |
| PyTorch matmul | 0.071 | 8.592 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.023 | 2.834 | 0.005 | 0.451 |
| PyTorch eager | 0.394 | 12.812 | 0.016 | 0.005 |
| torch.compile | 0.383 | 0.501 | 1.560 | 2.286 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.327 | 168.823 | 6.361 | 11.064 |
| PyTorch eager | 5.080 | 43.356 | 0.006 | 0.038 |
| torch.compile | 2.039 | 20.748 | 4.298 | 5.132 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.398 | 3.955 | 2.683 | 1.079 |
| PyTorch eager | 0.068 | 1.194 | 0.101 | 0.058 |
| torch.compile | 0.114 | 0.252 | 3.747 | 6.260 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.525 | 2.153 | 2.824 | 0.851 |
| xarray with CuPy | 0.569 | — | 0.237 | — |
| xarray with NumPy | — | 3.498 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.288 | 2.183 | 0.630 | 2.032 |
| xarray with CuPy | 0.750 | — | 0.120 | — |
| xarray with NumPy | — | 9.593 | — | 0.033 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.236 | 2.768 | 0.414 | 0.354 |
| CuPy sparse | 0.577 | — | 8.804 | — |
| SciPy sparse | — | 7.255 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.374 | 1.813 | 0.454 | 0.395 |
| CuPy | 1.764 | — | 5.918 | — |
| Parakeet (Arrow batch to result) | 1.730 | 2.697 | 0.004 | 0.003 |
| NumPy | — | 0.542 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 14.986 | 19.474 | 3.324 | 1.098 |
| CuPy | 0.926 | — | 1.130 | — |
| NumPy | — | 3.806 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.932 | 0.643 | 1.707 | 1.176 |
| CuPy | 0.861 | — | 1.780 | — |
| NumPy | — | 9.215 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.373 | 1.225 | 0.601 | 0.649 |
| CuPy | 0.501 | — | 1.064 | — |
| NumPy | — | 0.826 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.195 | 1.189 | 1.441 | 0.559 |
| CuPy | 0.297 | — | 0.280 | — |
| NumPy | — | 0.540 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.376 | 1.738 | 0.769 | 0.856 |
| CuPy | 0.850 | — | 0.091 | — |
| NumPy | — | 1.339 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.199 | 0.543 | 0.876 | 0.294 |
| CuPy | 0.132 | — | 0.260 | — |
| NumPy | — | 0.389 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.270 | 0.205 | 0.212 | 0.181 |
| RDKit bulk (CPU) | 0.026 | 0.036 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.941 | 9.441 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.247 | 5.870 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.24/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.208 | 0.713 | 0.567 | 0.621 |
| JAX ragged_dot | 0.342 | 5.828 | 3.108 | 0.168 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.188 | 0.466 | 0.228 | 0.222 |
| CuPy | 0.427 | — | 0.641 | — |
| NumPy | — | 1.721 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.182 | 0.356 | 0.208 | 0.201 |
| CuPy | 0.267 | — | 0.185 | — |
| NumPy | — | 0.990 | — | 0.002 |

<!-- end measurements -->
