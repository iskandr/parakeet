# Release benchmarks

<a id="overview"></a>

Parakeet v1.42.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.42.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.467 | 421.021 | 0.796 | 1.272 |
| Parakeet (comprehension) | 29.412 | 421.515 | 0.700 | 0.816 |
| Parakeet (par.* combinators) | 31.430 | 409.671 | 0.547 | 0.799 |
| Parakeet (par.map) | 29.414 | 429.620 | 0.280 | 0.939 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.280 | — | 0.220 | — |
| torch.compile | 17.307 | — | 5.074 | — |
| torch.compile (broadcast) | 73.740 | — | 6.718 | — |
| JAX jit | 130.063 | — | 0.326 | — |
| JAX jit (blocked GEMM) | 24.535 | 731.415 | 1.966 | 1.223 |
| Faiss (IndexFlatL2) | 18.342 | 1,606.834 | 0.083 | 1.822 |
| PyKeOps | 42.558 | 1,229.035 | 0.156 | 8.166 |
| Numba (parallel) | — | 1,693.253 | — | 2.880 |
| SciPy (cKDTree) | — | 3,201.476 | — | 3.660 |
| scikit-learn (brute) | — | 10,928.084 | — | 11.240 |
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
| Parakeet (NumPy style) · untiled | 6.381 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.127 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.382 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.130 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.126 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.170 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.131 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.171 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.130 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.334 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.148 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.331 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.007 | 1,901.135 | 1.794 | 2.228 |
| Parakeet (par.nn helpers) | 68.066 | 1,827.969 | 0.321 | 2.136 |
| Parakeet (comprehension) | 67.678 | 1,787.614 | 0.972 | 2.211 |
| Parakeet (par.* combinators) | 68.119 | 2,049.944 | 0.317 | 2.131 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.641 | — | 0.088 | — |
| torch.compile | 34.361 | — | 3.447 | — |
| torch.compile (broadcast) | 91.003 | — | 2.962 | — |
| JAX jit | 148.251 | — | 7.448 | — |
| JAX jit (blocked GEMM) | 48.879 | 4,829.754 | 1.246 | 6.617 |
| PyKeOps | 46.362 | 2,690.169 | 0.134 | 8.848 |
| Numba (parallel) | — | 2,414.741 | — | 4.351 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.418 | 3,106.502 | 2.366 | 3.454 |
| Parakeet (par.nn helpers) | 19.383 | 3,043.161 | 0.246 | 3.679 |
| Parakeet (par.* combinators) | 19.650 | 52,313.973 | 0.292 | 55.021 |
| CuPy | 122.989 | — | 4.252 | — |
| PyTorch SDPA | 12.461 | 92,581.917 | 0.065 | 103.718 |
| torch.compile | 12.461 | — | 0.103 | — |
| JAX jit | 22.244 | — | 2.961 | — |
| JAX jit (causal SDPA) | 22.339 | 1,991.085 | 0.513 | 1.998 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.367 | 20.724 | 0.405 | 0.264 |
| Parakeet (comprehension) | 13.371 | 23.277 | 0.353 | 0.290 |
| Parakeet (NumPy broadcast) | 13.368 | 21.691 | 0.262 | 0.282 |
| Parakeet (for loop) | 13.373 | 22.597 | 0.299 | 0.281 |
| CuPy | 26.345 | — | 0.781 | — |
| PyTorch (scatter_add) | 26.351 | 93.713 | 0.061 | 0.113 |
| torch.compile | 13.208 | — | 0.864 | — |
| JAX jit | 13.050 | — | 0.153 | — |
| JAX jit (segment sum) | 25.294 | 60.523 | 0.143 | 0.135 |
| Numba (parallel) | — | 30.867 | — | 2.135 |
| Numba (serial) | — | 64.462 | — | 0.635 |
| NumPy | — | 154.484 | — | 0.159 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 112.587 | Not run on this backend | 2.124 | — |
| Parakeet (BFS->DFS, CUDA) | 119.712 | Not run on this backend | 1.808 | — |
| XGBoost (CUDA hist, 1 tree) | 12.781 | — | 0.133 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 26.545 | — | 0.980 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 15.603 | — | 0.994 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 27.458 | — | 1.122 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 14.811 | — | 1.111 |
| scikit-learn (HistGB) | — | 128.152 | — | 0.172 |
| LightGBM (1 tree) | — | 24.306 | — | 0.060 |
| XGBoost (hist, 1 tree) | — | 13.172 | — | 0.029 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 61.557 | Not run on this backend | 0.065 | — |
| Parakeet (BFS->DFS, CUDA) | 60.459 | Not run on this backend | 0.062 | — |
| XGBoost (CUDA hist, 1 tree) | 13.853 | — | 0.014 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.730 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 6.756 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.560 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.553 | — | 0.007 |
| scikit-learn (HistGB) | — | 108.764 | — | 0.128 |
| LightGBM (1 tree) | — | 24.405 | — | 0.050 |
| XGBoost (hist, 1 tree) | — | 11.330 | — | 0.022 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.464 | 1,904.090 | 1.478 | 2.169 |
| Parakeet (par.nn helpers) | 37.464 | 1,890.140 | 0.229 | 2.014 |
| Parakeet (par.* combinators) | 37.386 | 1,909.765 | 0.534 | 2.043 |
| CuPy | 74.896 | — | 0.575 | — |
| PyTorch (cross_entropy) | 21.460 | 704.931 | 0.022 | 0.765 |
| torch.compile | 11.834 | — | 1.620 | — |
| JAX jit | 15.534 | — | 4.576 | — |
| JAX jit (blocked logsumexp) | 21.405 | 1,539.853 | 0.679 | 1.622 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.413 | 109.158 | 0.548 | 0.198 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 4.185 | 47.538 | 10.564 | 9.229 | 1.1e-07 | 9.9e-08 | 72 |
| Parakeet par.nn.Module FP32 | 5.520 | 56.462 | 8.690 | 9.397 | 1e-07 | 9.7e-08 | 87 |
| Parakeet NumPy functional TF32 | 3.361 | Not run on this backend | 12.396 | — | 7.8e-05 | — | 95 |
| Parakeet par.nn.Module TF32 | 3.872 | Not run on this backend | 11.646 | — | 7.7e-05 | — | 95 |
| torch.compile FP32 | 3.289 | 100.432 | 14.152 | 27.790 | 5.4e-08 | 1e-07 | — |
| torch.compile TF32 | 3.172 | — | 4.972 | — | 7.4e-05 | — | — |
| torch.compile SDPA TF32 | 3.419 | — | 8.562 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 2.227 | 34.764 | 19.780 | 1.418 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.761 | — | 6.458 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.864 | 486.218 | 0.060 | 0.745 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 24.950 | 421.946 | 12.206 | 17.050 | 2.3e-07 | 1.8e-07 | 126 |
| Parakeet par.nn.Module FP32 | 27.932 | 446.404 | 8.632 | 15.894 | 1.9e-07 | 2e-07 | 153 |
| Parakeet NumPy functional TF32 | 8.718 | Not run on this backend | 16.646 | — | 7.9e-05 | — | 142 |
| Parakeet par.nn.Module TF32 | 10.339 | Not run on this backend | 10.136 | — | 7.8e-05 | — | 169 |
| torch.compile FP32 | 9.282 | 317.196 | 10.888 | 14.862 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.625 | — | 8.378 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 5.477 | — | 10.234 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.095 | 286.737 | 28.661 | 1.460 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.568 | — | 9.332 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.804 | 1,777.390 | 0.082 | 2.025 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 100.633 | 2,029.282 | 11.291 | 30.140 | 2.4e-07 | 1.2e-07 | 183 |
| Parakeet par.nn.Module FP32 | 105.875 | 2,119.759 | 11.164 | 27.174 | 2.5e-07 | 1.3e-07 | 222 |
| Parakeet NumPy functional TF32 | 26.825 | Not run on this backend | 7.362 | — | 8.1e-05 (4 outlier leaves) | — | 195 |
| Parakeet par.nn.Module TF32 | 30.304 | Not run on this backend | 6.568 | — | 8.1e-05 (4 outlier leaves) | — | 234 |
| torch.compile FP32 | 44.050 | 1,191.155 | 15.567 | 18.735 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.085 | — | 11.475 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.756 | — | 11.343 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.661 | 1,127.927 | 35.168 | 2.470 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.259 | — | 9.354 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.42.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.053 | 0.506 |
| Parakeet TF32 PTX | 9.774 | 25.197 |
| Parakeet TF32 NVRTC | 8.486 | 19.238 |
| Parakeet TF32 nvcc | 8.608 | 19.258 |
| torch.compile FP32 | 8.293 | 10.795 |
| torch.compile TF32 | 3.950 | 6.261 |
| torch.compile SDPA TF32 | 4.053 | 6.580 |
| JAX jit FP32 | 11.840 | 22.445 |
| JAX jit TF32 | 5.978 | 7.095 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.486 | 1,265.087 | 0.538 | 3.140 |
| Parakeet (2D comprehension) | 24.854 | 1,157.679 | 0.374 | 1.276 |
| PyTorch (CUDA eager) | 301.685 | — | 0.447 | — |
| PyTorch (CUDA torch.compile) | 19.669 | — | 103.244 | — |
| JAX (CUDA jit) | 21.173 | — | 6.239 | — |
| Numba (parallel) | — | 986.751 | — | 1.845 |
| PyTorch (shifted stencil) | — | 15,124.300 | — | 15.967 |
| JAX (jit shifted stencil) | — | 2,271.586 | — | 3.143 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 22.796 | 715.371 | 2.428 | 1.162 |
| Parakeet (online parfor, O(N) mem) | 876.891 | 849.149 | 1.300 | 1.104 |
| PyTorch (CUDA eager) | 47.123 | — | 0.320 | — |
| PyTorch (CUDA torch.compile) | 17.367 | — | 31.864 | — |
| JAX (CUDA jit) | 12.356 | — | 3.977 | — |
| SciPy (cdist + logsumexp) | — | 21,371.674 | — | 21.294 |
| Numba (parallel online) | — | 1,053.905 | — | 3.124 |
| PyTorch (cdist + logsumexp) | — | 2,861.659 | — | 2.899 |
| JAX (jit + logsumexp) | — | 2,101.892 | — | 1.565 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.383 | 632.095 | 0.321 | 0.853 |
| Parakeet (NumPy vectorized) | 9.513 | 637.889 | 0.510 | 0.976 |
| PyTorch (CUDA eager) | 873.929 | — | 0.875 | — |
| JAX (CUDA jit) | 34.584 | — | 0.267 | — |
| NumPy (vectorized RK4) | — | 31,130.327 | — | 28.947 |
| Numba (parallel) | — | 588.721 | — | 1.191 |
| PyTorch (vectorized RK4) | — | 34,028.552 | — | 37.167 |
| JAX (jit + fori_loop) | — | 5,205.189 | — | 5.089 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 22,624.501 | 964.093 | 23.235 | 1.310 |
| Parakeet (par.value_and_grad) | 69.764 | 2,863.093 | 0.904 | 3.480 |
| Parakeet (closed-form grad) | 68.273 | 2,497.854 | 0.861 | 2.734 |
| PyTorch (CUDA autograd) | 35.064 | — | 0.140 | — |
| JAX (CUDA jit + value_and_grad) | 31.176 | — | 0.453 | — |
| NumPy (vectorized GD) | — | 2,284.236 | — | 2.271 |
| Numba (parallel) | — | 942.321 | — | 2.257 |
| PyTorch (autograd GD) | — | 6,150.595 | — | 6.508 |
| JAX (jit + value_and_grad) | — | 4,332.079 | — | 4.527 |
| scikit-learn (L-BFGS solver) | — | 514.912 | — | 0.500 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.189 | 28.151 | 0.374 | 0.951 |
| JAX (sorted segment sum) | 6.741 | — | 0.197 | — |
| Parakeet (comprehension) | Not run on this backend | 21.143 | — | 0.345 |
| Parakeet (loop, 1T) | Not run on this backend | 24.844 | — | 0.365 |
| SciPy (scipy.sparse CSR) | — | 57.681 | — | 0.070 |
| Numba (parallel) | — | 25.762 | — | 1.200 |
| PyTorch (sparse CSR mm) | — | 74.606 | — | 0.095 |
| JAX (jit segment_sum) | — | 178.171 | — | 0.426 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.452 | 1.647 | 0.384 | 0.245 |
| JAX (batched anti-diagonals) | 4.847 | — | 0.182 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.012 | — | 0.243 |
| Numba (parallel) | — | 1.854 | — | 1.201 |
| NumPy (anti-diagonal batched) | — | 1,048.035 | — | 1.063 |
| PyTorch (anti-diagonal batched) | — | 658.381 | — | 0.555 |
| JAX (vmap + lax.scan) | — | 60.714 | — | 0.409 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.166 | 2.908 | 0.441 | 0.265 |
| JAX (jit + lax.scan) | 3.163 | 38.290 | 0.149 | 0.243 |
| NumPy (batched vectorized) | — | 376.611 | — | 0.387 |
| Numba (parallel) | — | 3.404 | — | 1.716 |
| PyTorch (batched vectorized) | — | 142.475 | — | 0.150 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.243 | 3.717 | 0.415 | 1.759 |
| Parakeet (par.map) | 0.242 | Not run on this backend | 0.313 | — |
| Parakeet (comprehension) | 0.243 | 3.964 | 0.297 | 0.196 |
| PyTorch (torch.compile) | 0.143 | — | 3.397 | — |
| PyTorch (eager) | 0.664 | — | 0.067 | — |
| JAX (jit) | 0.444 | — | 0.203 | — |
| Parakeet (par operators) | Not run on this backend | 3.524 | — | 0.210 |
| Parakeet (loop, 1T) | Not run on this backend | 3.911 | — | 0.203 |
| NumPy (broadcast) | — | 110.463 | — | 0.133 |
| Numba (parallel) | — | 3.124 | — | 0.984 |
| Numba (1T) | — | 93.825 | — | 0.359 |
| PyTorch (CPU) | — | 1,015.306 | — | 1.234 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.159 | Not run on this backend | 0.325 | — |
| Parakeet (comprehension) | 0.161 | 3.548 | 0.346 | 0.189 |
| JAX (jit) | 4.254 | — | 0.170 | — |
| Parakeet (par operators) | Not run on this backend | 3.554 | — | 0.195 |
| Parakeet (loop, 1T) | Not run on this backend | 90.589 | — | 0.256 |
| NumPy (vectorized) | — | 575.131 | — | 0.535 |
| Numba (parallel) | — | 7.160 | — | 0.622 |
| Numba (1T) | — | 87.611 | — | 0.311 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.412 | Not run on this backend | 0.606 | — |
| Parakeet (NumPy) | 2.894 | 19.787 | 2.132 | 0.554 |
| Parakeet (comprehension) | 10.990 | 3.817 | 2.174 | 0.268 |
| PyTorch (torch.compile) | 0.418 | — | 1.418 | — |
| JAX (jit) | 0.543 | — | 1.813 | — |
| Parakeet (par operators) | Not run on this backend | 1.247 | — | 0.243 |
| Parakeet (loop, 1T) | Not run on this backend | 20.716 | — | 0.291 |
| NumPy (broadcast) | — | 1,028.141 | — | 1.017 |
| Numba (parallel) | — | 2.527 | — | 0.554 |
| PyTorch (broadcast) | — | 300.746 | — | 0.304 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.947 | 13.300 | 0.588 | 0.424 |
| Parakeet (par.parfor) | 0.562 | Not run on this backend | 0.363 | — |
| Parakeet (comprehension) | 0.872 | 14.505 | 0.383 | 0.349 |
| PyTorch (torch.compile) | 0.300 | — | 5.259 | — |
| JAX (jit) | 2.176 | — | 0.107 | — |
| Parakeet (par operators) | Not run on this backend | 9.811 | — | 0.297 |
| Parakeet (loop, 1T) | Not run on this backend | 60.842 | — | 0.340 |
| NumPy (slicing) | — | 25.572 | — | 0.028 |
| Numba (parallel) | — | 10.126 | — | 0.504 |
| PyTorch (conv2d) | — | 76.319 | — | 0.088 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.334 | Not run on this backend | 0.311 | — |
| JAX (associative_scan) | 0.976 | — | 1.590 | — |
| Parakeet (parallel scan) | Not run on this backend | 13.930 | — | 0.337 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.088 | — | 0.229 |
| Parakeet (1T) | Not run on this backend | 30.870 | — | 0.221 |
| SciPy (lfilter) | — | 64.946 | — | 0.232 |
| Numba (1T) | — | 22.910 | — | 0.154 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.888 | 13.698 | 0.981 | 0.511 |
| Parakeet (comprehension) | 3.879 | 12.750 | 1.028 | 0.511 |
| PyTorch (torch.compile) | 0.469 | — | 2.534 | — |
| JAX (jit) | 0.930 | — | 0.575 | — |
| Parakeet (loop, 1T) | Not run on this backend | 3,041.705 | — | 3.202 |
| NumPy (matmul + add.at) | — | 118.595 | — | 0.121 |
| Numba (parallel) | — | 10.303 | — | 3.139 |
| PyTorch (cdist + scatter) | — | 211.914 | — | 0.217 |
| scikit-learn (KMeans, 1 iter) | — | 47.392 | — | 0.088 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.42.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 7.994 | Not run on this backend | 0.500 | — |
| Parakeet (Biotite sequences to score) | 26.761 | 4.772 | 0.676 | 0.597 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.215 | — | 0.392 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.710 | — | 0.586 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.558 | — | 0.558 |
| Biopython (C PairwiseAligner) | — | 16.323 | — | 0.019 |
| Biotite (Cython align_optimal) | — | 25.267 | — | 0.028 |
| parasail (C SIMD) | — | 13.291 | — | 0.013 |
| Numba (parallel) | — | 1.135 | — | 1.380 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.693 | Not run on this backend | 0.682 | — |
| Parakeet (list[str] to result) | 45.084 | 2.445 | 0.609 | 0.340 |
| Parakeet (pandas Arrow strings to result) | 45.243 | 1.529 | 0.402 | 0.308 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.688 | — | 0.666 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.461 | — | 0.238 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.982 | — | 0.268 |
| edlib (C++ Myers) | — | 7.467 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.307 | — | 0.006 |
| Numba (parallel) | — | 0.694 | — | 3.398 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.346 | Not run on this backend | 1.974 | — |
| PyTorch (torch.compile float32) | 0.779 | — | 4.377 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 47.926 | — | 4.071 |
| Parakeet (tiled, 1T) | Not run on this backend | 57.127 | — | 0.486 |
| Parakeet (naive loop, 1T) | Not run on this backend | 60.751 | — | 0.268 |
| RDKit (C++ BulkTanimoto) | — | 326.163 | — | 0.323 |
| Numba (parallel) | — | 2.714 | — | 1.419 |
| SciPy (cdist jaccard) | — | 8,282.780 | — | 8.090 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.912 | Not run on this backend | 5.380 | — |
| Parakeet (comprehension) | 1.124 | Not run on this backend | 5.674 | — |
| Parakeet (Biotite atoms to result) | 1.722 | Not run on this backend | 5.297 | — |
| PyTorch (batched SVD) | 1.905 | 13.141 | 0.941 | 0.030 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.243 | — | 4.714 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.959 | — | 2.959 |
| Parakeet (naive loop, 1T) | Not run on this backend | 10.776 | — | 2.973 |
| NumPy (batched SVD) | — | 27.116 | — | 0.028 |
| Biotite (batched f32) | — | 27.028 | — | 0.027 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.303 | — | 2.910 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.441 | Not run on this backend | 0.338 | — |
| PyTorch (scatter_add) | 0.883 | — | 0.060 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 22.051 | — | 0.353 |
| Parakeet (scatter, 1T) | Not run on this backend | 22.224 | — | 0.230 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.043 | — | 0.235 |
| NumPy (6× bincount) | — | 35.254 | — | 0.042 |
| Numba (1T) | — | 7.824 | — | 0.291 |
| Numba (parallel) | — | 79.562 | — | 3.429 |
| PyTorch (scatter) | — | 29.889 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.197 | 2.392 | 0.674 | 0.438 |
| Parakeet (par.parfor) | 0.188 | 1.334 | 0.439 | 0.316 |
| Parakeet (NumPy) | 0.409 | 7.617 | 1.726 | 1.323 |
| Parakeet (Biotite atoms to result) | 1.724 | Not run on this backend | 6.651 | — |
| PyTorch (torch.compile) | 0.106 | — | 2.104 | — |
| JAX (jit) | 0.337 | — | 0.523 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.851 | — | 0.302 |
| NumPy (broadcast) | — | 38.949 | — | 0.046 |
| Biotite (dihedral) | — | 49.385 | — | 0.049 |
| Numba (parallel) | — | 1.144 | — | 1.088 |
| PyTorch (vectorized) | — | 23.424 | — | 0.025 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.649 | — | 5.710 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.449 | Not run on this backend | 0.511 | — |
| Parakeet (filter_pairs) | 1.454 | Not run on this backend | 0.582 | — |
| Parakeet (Biotite atoms to result) | 3.760 | 4.369 | 0.507 | 0.365 |
| PyTorch (cdist + nonzero) | 0.913 | — | 0.043 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.789 | — | 0.889 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.159 | — | 0.321 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.188 | — | 0.319 |
| Parakeet (loop, 1T) | Not run on this backend | 16.798 | — | 0.316 |
| SciPy (cKDTree.query_pairs) | — | 6.240 | — | 0.006 |
| Biotite (CellList) | — | 8.595 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 3.781 | — | 1.477 |
| SciPy (cdist full matrix) | — | 127.056 | — | 0.130 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 108.471 | 177.952 | 0.780 | 0.676 |
| Parakeet (FASTQ text pairs to result) | 184.504 | 199.057 | 0.820 | 0.702 |
| Parakeet (read comprehension) | Not run on this backend | 180.470 | — | 0.734 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 299.129 | — | 0.742 |
| Numba (parallel rolling) | — | 592.295 | — | 4.778 |
| Biotite (KmerAlphabet) | — | 6,739.422 | — | 12.809 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 7.963 | Not run on this backend | 1.056 | — |
| Parakeet (list[str] to result) | 9.898 | 4.702 | 0.335 | 0.231 |
| Parakeet (packed, multicore) | Not run on this backend | 1.378 | — | 0.680 |
| Parakeet (packed, 1T) | Not run on this backend | 10.744 | — | 0.609 |
| Numba (same unitig scoring, parallel) | — | 1.213 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 726.037 | Not run on this backend | 3.139 | — |
| Parakeet (list[str] to abundance) | 2,445.731 | 62.284 | 3.611 | 0.967 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 13.008 | — | 0.902 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 146.100 | — | 0.796 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 89.790 | — | 0.825 |
| Numba (parallel EC + EM) | — | 32.136 | — | 5.267 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.184 | 4.379 | 2.396 | 1.148 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.956 | — | 1.833 |
| Parakeet (1T) | Not run on this backend | 27.228 | — | 0.029 |
| Numba (parallel, 32T) | — | 11.354 | — | 13.645 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,238.853 | — | 2.143 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.873 | 1.972 | 0.806 | 0.630 |
| Parakeet (pandas, dense keys) | 1.779 | 3.693 | 0.673 | 1.013 |
| Parakeet (SeriesGroupBy .agg) | 1.767 | 3.609 | 0.471 | 0.685 |
| Parakeet (pandas, dynamic keys) | 28.080 | 66.011 | 1.047 | 0.897 |
| Parakeet (direct pd.DataFrame) | 27.227 | 70.021 | 0.779 | 0.869 |
| pandas (eager) | — | 30.625 | — | 0.036 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 64.570 | 96.911 | 1.029 | 0.779 |
| Parakeet (direct pd.DataFrame) | 71.079 | 141.544 | 0.825 | 0.848 |
| pandas (eager) | — | 41.317 | — | 0.048 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.172 | 15.175 | 0.865 | 1.095 |
| Parakeet (direct pd.DataFrame) | 18.264 | 19.591 | 0.795 | 0.783 |
| pandas (eager) | — | 9.066 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.310 | 2.709 | 0.371 | 0.364 |
| Parakeet (direct pd.DataFrame) | 5.403 | 8.957 | 0.257 | 0.285 |
| pandas (eager) | — | 5.381 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.187 | 2.363 | 0.396 | 0.615 |
| Parakeet (direct pd.Series) | 10.328 | 5.422 | 0.291 | 0.356 |
| pandas (eager) | — | 23.597 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 16.622 | 6.891 | 0.694 | 0.589 |
| Parakeet (direct pd.Series) | 18.632 | 9.732 | 0.490 | 0.438 |
| pandas (eager) | — | 29.277 | — | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.314 | 2.090 | 0.409 | 0.486 |
| Parakeet (direct pd.Series Arrow) | 1.531 | 2.776 | 0.270 | 0.318 |
| pandas (eager, object str) | — | 19.285 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 19.994 | — | 0.038 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.794 | 11.815 | 0.511 | 0.740 |
| Parakeet (direct pd.Series Float64) | 12.337 | 13.035 | 0.398 | 0.439 |
| pandas (eager) | — | 30.939 | — | 0.037 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.593 | 4.598 | 0.351 | 0.444 |
| Parakeet (direct pd.DataFrame) | 5.583 | 9.668 | 0.274 | 0.413 |
| pandas (eager) | — | 27.675 | — | 0.039 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.048 | 0.327 | 0.273 | 0.241 |
| Python class + NumPy (eager) | — | 1.696 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.604 | 2.435 | 0.239 | 0.190 |
| Parakeet (Alphabet LUT) | 1.754 | 1.041 | 0.236 | 0.203 |
| Parakeet (loop) | 1.069 | Not run on this backend | 0.246 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.531 | — | 0.221 |
| NumPy (broadcast) | — | 11.958 | — | 0.014 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.244 | 2.134 | 1.535 | 1.188 |
| pandas (eager) | — | 0.470 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.625 | 2.073 | 0.332 | 0.281 |
| pandas (eager) | — | 1.087 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 5.660 | 5.956 | 0.345 | 0.357 |
| pandas (eager) | — | 5.333 | — | 0.014 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.911 | 2.211 | 0.380 | 0.716 |
| pandas (eager) | — | 6.504 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.551 | 0.649 |
| Parakeet (comprehension) | 0.423 | 0.428 |
| Parakeet (par.* combinators) | 0.501 | 0.389 |
| Parakeet (par.map) | 0.589 | 0.401 |
| Parakeet (for loop) | 0.523 | 0.420 |
| Numba (parallel) | 0.472 | 1.208 |
| Faiss (IndexFlatL2) | 0.561 | 0.004 |
| SciPy (cKDTree) | 9.645 | 0.011 |
| scikit-learn (brute) | 1.137 | 0.019 |
| PyKeOps | 0.338 | 6.491 |
| PyTorch (cdist) | 255.317 | 0.250 |
| NumPy | 9.552 | 0.020 |
| JAX jit (blocked GEMM) | 0.559 | 0.233 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.127 | 0.413 |
| Parakeet (par.nn helpers) | 1.073 | 0.277 |
| Parakeet (comprehension) | 1.271 | 0.293 |
| Parakeet (par.* combinators) | 1.164 | 0.293 |
| Parakeet (for loop) | 2.080 | 0.339 |
| Numba (parallel) | 0.525 | 1.980 |
| PyKeOps | 0.788 | 7.009 |
| SciPy (cdist) | 1.601 | 0.005 |
| PyTorch (cdist) | 210.464 | 0.225 |
| NumPy | 10.251 | 0.011 |
| JAX jit (blocked GEMM) | 1.800 | 0.100 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.344 | 0.002 |
| Parakeet (comprehension) | 1.215 | 0.002 |
| Parakeet (par.* combinators) | 1.224 | 0.001 |
| Parakeet (par.map) | 1.256 | 0.001 |
| Parakeet (for loop) | 1.230 | 0.001 |
| Numba (parallel) | 3.312 | 0.003 |
| Faiss (IndexFlatL2) | 1.660 | 0.003 |
| SciPy (cKDTree) | 12.936 | 0.014 |
| scikit-learn (brute) | 18.082 | 0.019 |
| PyKeOps | 3.127 | 6.030 |
| PyTorch (cdist) | 212.240 | 0.197 |
| NumPy | 240.531 | 0.265 |
| JAX jit (blocked GEMM) | 4.736 | 0.092 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.823 | 0.005 |
| Parakeet (par.nn helpers) | 3.817 | 0.004 |
| Parakeet (comprehension) | 3.810 | 0.004 |
| Parakeet (par.* combinators) | 3.823 | 0.004 |
| Parakeet (for loop) | 9.916 | 0.010 |
| Numba (parallel) | 4.849 | 0.005 |
| PyKeOps | 5.252 | 5.857 |
| SciPy (cdist) | 84.870 | 0.079 |
| PyTorch (cdist) | 220.129 | 0.224 |
| NumPy | 275.981 | 0.282 |
| JAX jit (blocked GEMM) | 10.712 | 0.128 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.772 | 0.278 |
| Parakeet (par.nn helpers) | 1.645 | 0.282 |
| Parakeet (par.* combinators) | 6.376 | 0.425 |
| PyTorch SDPA | 528.463 | 0.536 |
| NumPy | 7.261 | 0.017 |
| JAX jit (causal SDPA) | 2.621 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.534 | 0.291 |
| Parakeet (par.nn helpers) | 2.628 | 0.289 |
| Parakeet (par.* combinators) | 1.604 | 0.328 |
| PyTorch (cross_entropy) | 1.544 | 0.006 |
| NumPy | 3.957 | 0.005 |
| JAX jit (blocked logsumexp) | 3.455 | 0.139 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.713 | 0.268 |
| Parakeet (comprehension) | 0.588 | 0.272 |
| Parakeet (NumPy broadcast) | 0.565 | 0.264 |
| Parakeet (for loop) | 0.589 | 0.257 |
| Numba (parallel) | 0.648 | 2.397 |
| Numba (serial) | 0.258 | 0.369 |
| PyTorch (scatter_add) | 0.460 | 0.001 |
| NumPy | 0.699 | 0.001 |
| JAX jit (segment sum) | 0.756 | 0.107 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.42.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`d540e3fa97c6`](https://github.com/iskandr/parakeet/commit/d540e3fa97c6e835ea1c48a575e7d56443afc1ea).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.42.0/benchmarks)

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
| Parakeet (planned) | 0.190 | 0.450 | 1.065 | 0.556 |
| Parakeet (source order) | 0.192 | 0.448 | 0.036 | 0.018 |
| JAX jit (factored) | 0.327 | 0.707 | 0.303 | 0.122 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.136 | 0.414 | 0.702 | 0.202 |
| Parakeet (source order) | 0.859 | 0.294 | 0.581 | 0.176 |
| JAX jit (factored) | 0.304 | 0.216 | 0.237 | 0.085 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.141 | 0.535 | 0.706 | 0.225 |
| Parakeet (source order) | 0.963 | 0.832 | 0.601 | 0.227 |
| JAX jit (factored) | 0.266 | 0.521 | 0.203 | 0.068 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.364 | 0.954 | 1.291 | 0.198 |
| Parakeet (separate projections) | 0.274 | 0.967 | 1.752 | 0.184 |
| JAX jit (factored) | 0.442 | 2.647 | 5.535 | 0.066 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.177 | 3.164 | 0.862 | 0.270 |
| StableHLO (JAX PJRT) | 0.457 | 0.545 | 1.469 | 0.066 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.142 | Not run on this backend | 0.278 | — |
| Parakeet (NVRTC) | 0.153 | Not run on this backend | 0.124 | — |
| JAX jit | 0.331 | 0.606 | 0.112 | 0.016 |
| Parakeet (CPU) | Not run on this backend | 0.174 | — | 0.252 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.396 | 2.290 | 0.901 | 0.598 |
| JAX jit (sorted segment reductions) | 0.624 | 5.922 | 0.493 | 0.441 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.617 | 1.915 | 0.537 | 0.329 |
| JAX jit (rolling hyperplane JVP) | 3.309 | 7.838 | 0.203 | 0.305 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.520 | 2.342 | 0.653 | 0.692 |
| JAX jit (rolling hyperplanes) | 3.955 | 3.825 | 0.302 | 0.300 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.305 | 1.374 | 0.492 | 0.570 |
| Parakeet (Arrow input) | 5.935 | 8.209 | 0.346 | 0.225 |
| pandas Categorical | — | 0.046 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.186 | 1.994 | 0.287 | 0.191 |
| JAX jit (static dictionary) | 0.312 | 0.466 | 0.199 | 0.112 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.313 | 1.066 | 0.413 | 0.451 |
| JAX jit (packed gather) | 0.330 | 0.661 | 0.139 | 0.121 |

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
| Parakeet | 0.537 | 9.135 | 2.621 | 0.544 |
| PyTorch matmul | 0.051 | 83.218 | 0.250 | 0.086 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.544 | 3.080 | 1.731 | 0.540 |
| PyTorch matmul | 0.094 | 7.225 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.536 | 1.817 | 2.303 | 0.441 |
| PyTorch matmul | 0.037 | 78.171 | 0.203 | 0.080 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.560 | 1.144 | 1.500 | 0.484 |
| PyTorch matmul | 0.096 | 8.739 | 0.001 | 0.013 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.935 | 14.235 | 0.004 | 0.515 |
| PyTorch eager | 0.644 | 11.454 | 0.001 | 0.010 |
| torch.compile | 0.612 | 3.011 | 1.954 | 2.393 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 12.925 | 122.477 | 14.207 | 6.869 |
| PyTorch eager | 7.304 | 101.976 | 0.012 | 0.158 |
| torch.compile | 3.311 | 52.963 | 12.606 | 7.075 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.526 | 1.596 | 3.752 | 0.587 |
| PyTorch eager | 0.084 | 1.391 | 0.182 | 0.019 |
| torch.compile | 0.178 | 1.471 | 7.657 | 20.138 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.329 | 2.135 | 3.902 | 0.794 |
| xarray with CuPy | 0.484 | — | 0.315 | — |
| xarray with NumPy | — | 3.451 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.773 | 2.164 | 0.588 | 1.721 |
| xarray with CuPy | 0.719 | — | 0.115 | — |
| xarray with NumPy | — | 9.715 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.202 | 2.070 | 0.408 | 0.329 |
| CuPy sparse | 0.460 | — | 8.586 | — |
| SciPy sparse | — | 7.234 | — | 0.014 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.351 | 1.802 | 0.424 | 0.352 |
| CuPy | 1.316 | — | 5.812 | — |
| Parakeet (Arrow batch to result) | 1.560 | 2.498 | 0.003 | 0.003 |
| NumPy | — | 0.586 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.215 | 22.977 | 2.391 | 0.807 |
| CuPy | 0.713 | — | 0.996 | — |
| NumPy | — | 5.343 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.656 | 0.949 | 1.554 | 0.915 |
| CuPy | 0.666 | — | 1.667 | — |
| NumPy | — | 8.575 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.278 | 1.092 | 0.918 | 0.633 |
| CuPy | 0.394 | — | 1.009 | — |
| NumPy | — | 0.860 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.171 | 0.947 | 1.126 | 0.478 |
| CuPy | 0.225 | — | 0.260 | — |
| NumPy | — | 0.628 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.294 | 1.653 | 0.799 | 0.730 |
| CuPy | 0.654 | — | 0.084 | — |
| NumPy | — | 1.418 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.169 | 7.426 | 0.275 | 0.306 |
| CuPy | 0.091 | — | 0.301 | — |
| NumPy | — | 0.375 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 0.209 | 0.203 | 0.187 |
| RDKit bulk (CPU) | 0.023 | 0.028 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.214 | 10.183 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 4.965 | 6.607 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.42.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.185 | 1.009 | 0.402 | 0.617 |
| JAX ragged_dot | 0.221 | 6.507 | 2.499 | 0.200 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.172 | 0.585 | 0.215 | 0.270 |
| CuPy | 0.329 | — | 0.566 | — |
| NumPy | — | 1.779 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.165 | 0.443 | 0.199 | 0.232 |
| CuPy | 0.187 | — | 0.167 | — |
| NumPy | — | 1.083 | — | 0.002 |

<!-- end measurements -->
