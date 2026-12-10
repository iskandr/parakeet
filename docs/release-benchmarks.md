# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.5 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.5) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.568 | 425.620 | 1.244 | 1.291 |
| Parakeet (comprehension) | 29.590 | 422.735 | 0.324 | 0.805 |
| Parakeet (par.* combinators) | 31.491 | 389.815 | 0.852 | 0.855 |
| Parakeet (par.map) | 29.601 | 444.252 | 0.326 | 0.860 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.217 | — | 0.271 | — |
| torch.compile | 19.342 | — | 6.916 | — |
| torch.compile (broadcast) | 79.472 | — | 7.131 | — |
| JAX jit | 130.510 | — | 0.360 | — |
| JAX jit (blocked GEMM) | 25.145 | 796.856 | 2.657 | 1.022 |
| Faiss (IndexFlatL2) | 17.626 | 1,190.609 | 0.113 | 1.339 |
| PyKeOps | 42.749 | 1,244.804 | 0.215 | 7.696 |
| Numba (parallel) | — | 1,606.301 | — | 2.907 |
| SciPy (cKDTree) | — | 2,566.347 | — | 2.927 |
| scikit-learn (brute) | — | 10,460.796 | — | 11.144 |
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
| Parakeet (NumPy style) · untiled | 7.443 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.537 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.489 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.593 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.194 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.597 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.260 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.615 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.699 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.914 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.479 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.804 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.360 | 1,854.278 | 2.026 | 2.335 |
| Parakeet (par.nn helpers) | 68.353 | 2,010.786 | 0.363 | 2.211 |
| Parakeet (comprehension) | 68.374 | 1,905.167 | 1.060 | 2.279 |
| Parakeet (par.* combinators) | 68.307 | 1,972.289 | 0.364 | 2.239 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.672 | — | 0.094 | — |
| torch.compile | 37.251 | — | 4.304 | — |
| torch.compile (broadcast) | 97.353 | — | 3.562 | — |
| JAX jit | 149.941 | — | 6.203 | — |
| JAX jit (blocked GEMM) | 50.638 | 4,220.203 | 1.515 | 5.447 |
| PyKeOps | 46.503 | 2,486.330 | 0.153 | 9.066 |
| Numba (parallel) | — | 2,587.833 | — | 4.474 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.125 | 434.496 | 2.974 | 0.888 |
| Parakeet (par.nn helpers) | 20.119 | 453.323 | 0.284 | 0.871 |
| Parakeet (par.* combinators) | 14.905 | 446.278 | 2.942 | 0.971 |
| CuPy | 125.458 | — | 5.378 | — |
| PyTorch SDPA | 14.072 | 97,155.977 | 0.077 | 115.291 |
| torch.compile | 14.154 | — | 0.140 | — |
| JAX jit | 23.828 | — | 3.241 | — |
| JAX jit (causal SDPA) | 23.899 | 2,161.012 | 0.570 | 2.046 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.395 | 17.805 | 0.480 | 0.316 |
| Parakeet (comprehension) | 13.418 | 26.419 | 0.398 | 0.318 |
| Parakeet (NumPy broadcast) | 13.406 | 27.521 | 0.318 | 0.320 |
| Parakeet (for loop) | 13.403 | 26.783 | 0.352 | 0.313 |
| CuPy | 26.363 | — | 0.967 | — |
| PyTorch (scatter_add) | 26.357 | 69.612 | 0.091 | 0.108 |
| torch.compile | 13.250 | — | 1.221 | — |
| JAX jit | 13.326 | — | 0.222 | — |
| JAX jit (segment sum) | 25.541 | 59.024 | 0.174 | 0.138 |
| Numba (parallel) | — | 9.090 | — | 2.542 |
| Numba (serial) | — | 47.181 | — | 0.413 |
| NumPy | — | 118.773 | — | 0.124 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 112.365 | Not run on this backend | 1.581 | — |
| Parakeet (BFS->DFS, CUDA) | 118.399 | Not run on this backend | 1.364 | — |
| XGBoost (CUDA hist, 1 tree) | 7.257 | — | 0.086 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 22.309 | — | 0.941 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 10.453 | — | 1.087 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 21.013 | — | 0.898 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.088 | — | 1.276 |
| scikit-learn (HistGB) | — | 70.785 | — | 0.094 |
| LightGBM (1 tree) | — | 4.050 | — | 0.034 |
| XGBoost (hist, 1 tree) | — | 2.937 | — | 0.014 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 72.212 | Not run on this backend | 0.138 | — |
| Parakeet (BFS->DFS, CUDA) | 76.975 | Not run on this backend | 0.082 | — |
| XGBoost (CUDA hist, 1 tree) | 7.736 | — | 0.009 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.089 | — | 0.015 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.077 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.061 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.872 | — | 0.006 |
| scikit-learn (HistGB) | — | 55.604 | — | 0.066 |
| LightGBM (1 tree) | — | 6.681 | — | 0.025 |
| XGBoost (hist, 1 tree) | — | 3.052 | — | 0.033 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.832 | 2,662.144 | 2.524 | 2.986 |
| Parakeet (par.nn helpers) | 37.940 | 2,635.890 | 0.269 | 3.010 |
| Parakeet (par.* combinators) | 37.799 | 2,547.458 | 0.630 | 2.859 |
| CuPy | 77.583 | — | 0.678 | — |
| PyTorch (cross_entropy) | 20.955 | 748.031 | 0.021 | 1.147 |
| torch.compile | 13.840 | — | 2.283 | — |
| JAX jit | 16.353 | — | 4.423 | — |
| JAX jit (blocked logsumexp) | 23.218 | 1,916.121 | 0.803 | 1.751 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.358 | 25.643 | 0.560 | 0.142 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.237 | 35.765 | 10.876 | 7.055 | 4.6e-08 | 9.2e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.003 | 34.661 | 5.098 | 7.178 | 6.3e-08 | 9e-08 | 98 |
| Parakeet NumPy functional TF32 | 2.304 | Not run on this backend | 7.917 | — | 7.2e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 2.171 | Not run on this backend | 5.073 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 3.530 | 45.586 | 14.885 | 24.590 | 6.6e-08 | 1e-07 | — |
| torch.compile TF32 | 3.628 | — | 6.233 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.778 | — | 9.604 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 3.098 | 29.954 | 19.547 | 1.219 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.533 | — | 6.170 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.711 | 169.349 | 0.070 | 0.474 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.133 | 501.235 | 9.941 | 14.326 | 2.1e-07 | 1.9e-07 | 202 |
| Parakeet par.nn.Module FP32 | 11.427 | 423.356 | 6.970 | 13.651 | 2.1e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.145 | Not run on this backend | 7.207 | — | 7.8e-05 (1 outlier leaf) | — | 202 |
| Parakeet par.nn.Module TF32 | 6.798 | Not run on this backend | 5.326 | — | 7.9e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.357 | 215.007 | 12.779 | 12.839 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.747 | — | 10.302 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 6.120 | — | 10.364 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.725 | 249.384 | 30.288 | 1.263 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.558 | — | 8.072 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.171 | 1,134.107 | 0.114 | 1.435 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 56.312 | 2,110.115 | 10.181 | 26.080 | 1.8e-07 | 1.2e-07 | 295 |
| Parakeet par.nn.Module FP32 | 56.409 | 1,904.186 | 9.607 | 25.475 | 1.7e-07 | 1.2e-07 | 268 |
| Parakeet NumPy functional TF32 | 23.100 | Not run on this backend | 7.452 | — | 8.1e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 22.687 | Not run on this backend | 7.040 | — | 8.2e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.422 | 1,009.808 | 16.737 | 16.549 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.919 | — | 13.878 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.985 | — | 13.438 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.141 | 1,088.227 | 32.019 | 2.272 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.168 | — | 9.153 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.5/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.767 | 0.657 |
| Parakeet TF32 PTX | 5.701 | 18.446 |
| Parakeet TF32 NVRTC | 5.192 | 14.227 |
| Parakeet TF32 nvcc | 6.173 | 13.689 |
| torch.compile FP32 | 8.361 | 2.633 |
| torch.compile TF32 | 5.553 | 0.847 |
| torch.compile SDPA TF32 | 6.024 | 0.776 |
| JAX jit FP32 | 11.045 | 29.764 |
| JAX jit TF32 | 7.150 | 7.903 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.295 | 1,508.308 | 0.595 | 3.153 |
| Parakeet (2D comprehension) | 24.536 | 1,046.556 | 0.338 | 1.256 |
| PyTorch (CUDA eager) | 316.443 | — | 0.421 | — |
| PyTorch (CUDA torch.compile) | 16.327 | — | 112.623 | — |
| JAX (CUDA jit) | 24.952 | — | 6.260 | — |
| Numba (parallel) | — | 1,047.087 | — | 2.007 |
| PyTorch (shifted stencil) | — | 15,869.848 | — | 15.117 |
| JAX (jit shifted stencil) | — | 2,542.570 | — | 3.277 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.446 | 873.970 | 2.577 | 1.661 |
| Parakeet (online parfor, O(N) mem) | 849.022 | 1,137.082 | 1.313 | 1.648 |
| PyTorch (CUDA eager) | 48.067 | — | 0.324 | — |
| PyTorch (CUDA torch.compile) | 16.293 | — | 29.656 | — |
| JAX (CUDA jit) | 12.346 | — | 4.160 | — |
| SciPy (cdist + logsumexp) | — | 22,644.454 | — | 22.796 |
| Numba (parallel online) | — | 1,042.049 | — | 2.957 |
| PyTorch (cdist + logsumexp) | — | 2,684.767 | — | 2.666 |
| JAX (jit + logsumexp) | — | 1,835.367 | — | 1.268 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.784 | 627.621 | 0.309 | 0.806 |
| Parakeet (NumPy vectorized) | 10.337 | 656.821 | 0.586 | 1.089 |
| PyTorch (CUDA eager) | 906.590 | — | 0.907 | — |
| JAX (CUDA jit) | 36.227 | — | 0.258 | — |
| NumPy (vectorized RK4) | — | 29,992.051 | — | 31.174 |
| Numba (parallel) | — | 625.970 | — | 1.197 |
| PyTorch (vectorized RK4) | — | 10,856.587 | — | 9.034 |
| JAX (jit + fori_loop) | — | 5,309.796 | — | 4.858 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.931 | 1,091.440 | 1.508 | 1.390 |
| Parakeet (par.value_and_grad) | 69.141 | 2,527.212 | 0.841 | 3.068 |
| Parakeet (closed-form grad) | 69.157 | 2,613.185 | 0.709 | 2.905 |
| PyTorch (CUDA autograd) | 36.685 | — | 0.210 | — |
| JAX (CUDA jit + value_and_grad) | 33.123 | — | 0.425 | — |
| NumPy (vectorized GD) | — | 2,168.893 | — | 2.234 |
| Numba (parallel) | — | 126.717 | — | 1.515 |
| PyTorch (autograd GD) | — | 6,946.400 | — | 7.123 |
| JAX (jit + value_and_grad) | — | 5,098.080 | — | 4.996 |
| scikit-learn (L-BFGS solver) | — | 587.775 | — | 0.546 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.264 | 21.100 | 0.348 | 0.710 |
| JAX (sorted segment sum) | 6.900 | — | 0.227 | — |
| Parakeet (comprehension) | Not run on this backend | 18.163 | — | 0.278 |
| Parakeet (loop, 1T) | Not run on this backend | 19.210 | — | 0.311 |
| SciPy (scipy.sparse CSR) | — | 55.289 | — | 0.057 |
| Numba (parallel) | — | 16.455 | — | 1.053 |
| PyTorch (sparse CSR mm) | — | 20.436 | — | 0.045 |
| JAX (jit segment_sum) | — | 153.767 | — | 0.390 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.162 | 1.628 | 0.390 | 0.272 |
| JAX (batched anti-diagonals) | 4.230 | — | 0.177 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.957 | — | 0.273 |
| Numba (parallel) | — | 0.899 | — | 1.004 |
| NumPy (anti-diagonal batched) | — | 1,045.669 | — | 1.023 |
| PyTorch (anti-diagonal batched) | — | 177.256 | — | 0.205 |
| JAX (vmap + lax.scan) | — | 64.258 | — | 0.398 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.193 | 2.404 | 0.423 | 0.281 |
| JAX (jit + lax.scan) | 3.115 | 36.804 | 0.155 | 0.256 |
| NumPy (batched vectorized) | — | 371.877 | — | 0.396 |
| Numba (parallel) | — | 1.490 | — | 1.635 |
| PyTorch (batched vectorized) | — | 78.845 | — | 0.076 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.251 | 3.932 | 0.521 | 1.990 |
| Parakeet (par.map) | 0.243 | Not run on this backend | 0.298 | — |
| Parakeet (comprehension) | 0.220 | 3.863 | 0.273 | 0.192 |
| PyTorch (torch.compile) | 0.131 | — | 3.824 | — |
| PyTorch (eager) | 0.643 | — | 0.092 | — |
| JAX (jit) | 0.355 | — | 0.199 | — |
| Parakeet (par operators) | Not run on this backend | 3.672 | — | 0.214 |
| Parakeet (loop, 1T) | Not run on this backend | 3.888 | — | 0.198 |
| NumPy (broadcast) | — | 120.991 | — | 0.146 |
| Numba (parallel) | — | 1.930 | — | 0.946 |
| Numba (1T) | — | 87.963 | — | 0.344 |
| PyTorch (CPU) | — | 1,082.534 | — | 1.193 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.166 | Not run on this backend | 0.252 | — |
| Parakeet (comprehension) | 0.166 | 3.678 | 0.282 | 0.187 |
| JAX (jit) | 3.572 | — | 0.165 | — |
| Parakeet (par operators) | Not run on this backend | 3.669 | — | 0.223 |
| Parakeet (loop, 1T) | Not run on this backend | 89.592 | — | 0.267 |
| NumPy (vectorized) | — | 1,031.035 | — | 0.736 |
| Numba (parallel) | — | 6.249 | — | 0.604 |
| Numba (1T) | — | 84.866 | — | 0.291 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.355 | Not run on this backend | 0.500 | — |
| Parakeet (NumPy) | 0.358 | 1.061 | 0.493 | 0.214 |
| Parakeet (comprehension) | 0.354 | 1.113 | 0.499 | 0.229 |
| PyTorch (torch.compile) | 0.455 | — | 1.378 | — |
| JAX (jit) | 0.549 | — | 1.696 | — |
| Parakeet (par operators) | Not run on this backend | 1.067 | — | 0.226 |
| Parakeet (loop, 1T) | Not run on this backend | 19.083 | — | 0.309 |
| NumPy (broadcast) | — | 988.100 | — | 0.989 |
| Numba (parallel) | — | 1.904 | — | 0.550 |
| PyTorch (broadcast) | — | 340.079 | — | 0.344 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.437 | 12.529 | 0.377 | 0.353 |
| Parakeet (par.parfor) | 0.454 | Not run on this backend | 0.322 | — |
| Parakeet (comprehension) | 0.606 | 28.354 | 0.446 | 0.370 |
| PyTorch (torch.compile) | 0.254 | — | 5.362 | — |
| JAX (jit) | 1.861 | — | 0.084 | — |
| Parakeet (par operators) | Not run on this backend | 16.715 | — | 0.302 |
| Parakeet (loop, 1T) | Not run on this backend | 17.972 | — | 0.297 |
| NumPy (slicing) | — | 25.347 | — | 0.028 |
| Numba (parallel) | — | 2.512 | — | 0.508 |
| PyTorch (conv2d) | — | 52.569 | — | 0.088 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.091 | Not run on this backend | 0.454 | — |
| JAX (associative_scan) | 0.818 | — | 1.732 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.983 | — | 0.250 |
| Parakeet (SciPy lfilter) | Not run on this backend | 11.982 | — | 0.349 |
| Parakeet (1T) | Not run on this backend | 29.842 | — | 0.201 |
| SciPy (lfilter) | — | 63.495 | — | 0.064 |
| Numba (1T) | — | 22.517 | — | 0.146 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.259 | 12.846 | 0.896 | 0.506 |
| Parakeet (comprehension) | 1.276 | 13.166 | 0.775 | 0.506 |
| PyTorch (torch.compile) | 0.531 | — | 2.533 | — |
| JAX (jit) | 0.971 | — | 0.514 | — |
| Parakeet (loop, 1T) | Not run on this backend | 84.914 | — | 0.390 |
| NumPy (matmul + add.at) | — | 120.415 | — | 0.119 |
| Numba (parallel) | — | 9.079 | — | 3.123 |
| PyTorch (cdist + scatter) | — | 235.794 | — | 0.251 |
| scikit-learn (KMeans, 1 iter) | — | 49.915 | — | 0.089 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.5/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.458 | Not run on this backend | 0.584 | — |
| Parakeet (Biotite sequences to score) | 15.494 | 3.839 | 0.812 | 0.499 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.919 | — | 0.336 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.330 | — | 0.542 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.189 | — | 0.479 |
| Biopython (C PairwiseAligner) | — | 15.336 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 23.689 | — | 0.026 |
| parasail (C SIMD) | — | 13.460 | — | 0.013 |
| Numba (parallel) | — | 0.366 | — | 1.265 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.826 | Not run on this backend | 0.846 | — |
| Parakeet (list[str] to result) | 4.123 | 1.836 | 0.613 | 0.318 |
| Parakeet (pandas Arrow strings to result) | 4.292 | 1.226 | 0.367 | 0.321 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.627 | — | 0.714 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.753 | — | 0.273 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.196 | — | 0.242 |
| edlib (C++ Myers) | — | 7.218 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.939 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 2.324 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.289 | Not run on this backend | 1.555 | — |
| PyTorch (torch.compile float32) | 0.669 | — | 3.192 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 31.871 | — | 2.019 |
| Parakeet (tiled, 1T) | Not run on this backend | 56.749 | — | 0.444 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.215 | — | 0.229 |
| RDKit (C++ BulkTanimoto) | — | 370.915 | — | 0.370 |
| Numba (parallel) | — | 1.860 | — | 0.797 |
| SciPy (cdist jaccard) | — | 7,808.256 | — | 7.826 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.806 | Not run on this backend | 4.543 | — |
| Parakeet (comprehension) | 0.933 | Not run on this backend | 4.861 | — |
| Parakeet (Biotite atoms to result) | 1.507 | Not run on this backend | 4.586 | — |
| PyTorch (batched SVD) | 1.722 | 6.898 | 0.860 | 0.032 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.050 | — | 2.907 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.949 | — | 2.675 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.125 | — | 2.155 |
| NumPy (batched SVD) | — | 26.360 | — | 0.027 |
| Biotite (batched f32) | — | 26.291 | — | 0.027 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.776 | — | 2.784 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.355 | Not run on this backend | 0.302 | — |
| PyTorch (scatter_add) | 0.759 | — | 0.034 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 28.060 | — | 0.315 |
| Parakeet (scatter, 1T) | Not run on this backend | 29.000 | — | 0.228 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.595 | — | 0.220 |
| NumPy (6× bincount) | — | 32.554 | — | 0.038 |
| Numba (1T) | — | 7.619 | — | 0.253 |
| Numba (parallel) | — | 75.672 | — | 3.187 |
| PyTorch (scatter) | — | 26.038 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.214 | 1.975 | 0.613 | 0.423 |
| Parakeet (par.parfor) | 0.173 | 1.042 | 0.388 | 0.274 |
| Parakeet (NumPy) | 0.334 | 5.354 | 1.386 | 1.238 |
| Parakeet (Biotite atoms to result) | 1.415 | Not run on this backend | 4.946 | — |
| PyTorch (torch.compile) | 0.115 | — | 1.993 | — |
| JAX (jit) | 0.372 | — | 0.527 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.062 | — | 0.441 |
| NumPy (broadcast) | — | 33.369 | — | 0.038 |
| Biotite (dihedral) | — | 42.339 | — | 0.043 |
| Numba (parallel) | — | 0.372 | — | 0.945 |
| PyTorch (vectorized) | — | 10.448 | — | 0.016 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 5.899 | — | 3.948 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.168 | Not run on this backend | 0.418 | — |
| Parakeet (filter_pairs) | 2.781 | Not run on this backend | 0.476 | — |
| Parakeet (Biotite atoms to result) | 4.668 | 3.455 | 0.369 | 0.322 |
| PyTorch (cdist + nonzero) | 0.856 | — | 0.056 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.277 | — | 0.830 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.744 | — | 0.279 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.662 | — | 0.276 |
| Parakeet (loop, 1T) | Not run on this backend | 18.259 | — | 0.268 |
| SciPy (cKDTree.query_pairs) | — | 5.874 | — | 0.010 |
| Biotite (CellList) | — | 8.116 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.430 | — | 1.314 |
| SciPy (cdist full matrix) | — | 119.123 | — | 0.115 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 105.091 | 139.354 | 0.670 | 0.572 |
| Parakeet (FASTQ text pairs to result) | 174.981 | 184.887 | 1.312 | 0.572 |
| Parakeet (read comprehension) | Not run on this backend | 151.653 | — | 0.678 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 274.775 | — | 0.651 |
| Numba (parallel rolling) | — | 541.047 | — | 4.295 |
| Biotite (KmerAlphabet) | — | 5,981.345 | — | 10.078 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.765 | Not run on this backend | 0.896 | — |
| Parakeet (list[str] to result) | 6.275 | 3.150 | 0.276 | 0.192 |
| Parakeet (packed, multicore) | Not run on this backend | 0.913 | — | 0.629 |
| Parakeet (packed, 1T) | Not run on this backend | 9.417 | — | 0.511 |
| Numba (same unitig scoring, parallel) | — | 0.289 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 15.579 | Not run on this backend | 0.875 | — |
| Parakeet (list[str] to abundance) | 62.521 | 54.528 | 1.445 | 0.872 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.459 | — | 0.782 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 126.866 | — | 0.729 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.518 | — | 0.646 |
| Numba (parallel EC + EM) | — | 10.864 | — | 4.819 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 17.518 | 3.914 | 2.175 | 1.083 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.084 | — | 1.804 |
| Parakeet (1T) | Not run on this backend | 25.034 | — | 0.032 |
| Numba (parallel, 32T) | — | 11.400 | — | 12.744 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,249.070 | — | 2.165 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.127 | 1.736 | 0.845 | 0.818 |
| Parakeet (pandas, dense keys) | 1.131 | 1.976 | 0.495 | 0.986 |
| Parakeet (SeriesGroupBy .agg) | 1.185 | 2.013 | 0.345 | 0.545 |
| Parakeet (pandas, dynamic keys) | 10.049 | 16.605 | 1.003 | 1.078 |
| Parakeet (direct pd.DataFrame) | 10.420 | 17.311 | 0.666 | 1.071 |
| pandas (eager) | — | 22.923 | — | 0.038 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.391 | 28.600 | 1.137 | 1.356 |
| Parakeet (direct pd.DataFrame) | 20.054 | 30.575 | 0.806 | 1.375 |
| pandas (eager) | — | 38.806 | — | 0.037 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.507 | 18.353 | 0.687 | 1.084 |
| Parakeet (direct pd.DataFrame) | 24.682 | 22.723 | 0.534 | 0.752 |
| pandas (eager) | — | 9.153 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.044 | 1.638 | 0.308 | 0.317 |
| Parakeet (direct pd.DataFrame) | 1.532 | 2.462 | 0.221 | 0.268 |
| pandas (eager) | — | 4.925 | — | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.460 | 1.793 | 0.328 | 0.507 |
| Parakeet (direct pd.Series) | 7.498 | 2.155 | 0.233 | 0.278 |
| pandas (eager) | — | 20.921 | — | 0.037 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.957 | 5.957 | 0.586 | 0.513 |
| Parakeet (direct pd.Series) | 11.835 | 5.432 | 0.418 | 0.386 |
| pandas (eager) | — | 40.087 | — | 0.039 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.936 | 1.655 | 0.347 | 0.506 |
| Parakeet (direct pd.Series Arrow) | 1.264 | 2.049 | 0.252 | 0.279 |
| pandas (eager, object str) | — | 17.977 | — | 0.029 |
| pandas (eager, pyarrow str) | — | 18.483 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.086 | 10.721 | 0.469 | 0.618 |
| Parakeet (direct pd.Series Float64) | 11.430 | 10.738 | 0.346 | 0.407 |
| pandas (eager) | — | 27.814 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.094 | 2.464 | 0.297 | 0.346 |
| Parakeet (direct pd.DataFrame) | 1.538 | 3.200 | 0.206 | 0.309 |
| pandas (eager) | — | 26.376 | — | 0.033 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.846 | 0.326 | 0.235 | 0.233 |
| Python class + NumPy (eager) | — | 1.334 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.306 | 2.268 | 0.198 | 0.178 |
| Parakeet (Alphabet LUT) | 1.427 | 0.915 | 0.197 | 0.183 |
| Parakeet (loop) | 0.999 | Not run on this backend | 0.211 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.522 | — | 0.214 |
| NumPy (broadcast) | — | 15.678 | — | 0.013 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.567 | 1.535 | 1.210 | 1.307 |
| pandas (eager) | — | 0.385 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.881 | 0.710 | 0.263 | 0.241 |
| pandas (eager) | — | 0.938 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.257 | 2.015 | 0.291 | 0.315 |
| pandas (eager) | — | 4.166 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.836 | 1.369 | 0.301 | 0.392 |
| pandas (eager) | — | 5.735 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.396 | 0.735 |
| Parakeet (comprehension) | 0.418 | 0.381 |
| Parakeet (par.* combinators) | 0.364 | 0.391 |
| Parakeet (par.map) | 0.413 | 0.392 |
| Parakeet (for loop) | 0.377 | 0.448 |
| Numba (parallel) | 0.050 | 1.281 |
| Faiss (IndexFlatL2) | 0.060 | 0.004 |
| SciPy (cKDTree) | 10.037 | 0.014 |
| scikit-learn (brute) | 1.165 | 0.023 |
| PyKeOps | 0.087 | 6.458 |
| PyTorch (cdist) | 207.311 | 0.262 |
| NumPy | 9.569 | 0.020 |
| JAX jit (blocked GEMM) | 0.581 | 0.198 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.018 | 0.370 |
| Parakeet (par.nn helpers) | 0.971 | 0.246 |
| Parakeet (comprehension) | 0.998 | 0.290 |
| Parakeet (par.* combinators) | 0.956 | 0.248 |
| Parakeet (for loop) | 0.851 | 0.278 |
| Numba (parallel) | 0.101 | 1.832 |
| PyKeOps | 0.167 | 6.193 |
| SciPy (cdist) | 1.374 | 0.007 |
| PyTorch (cdist) | 210.957 | 0.178 |
| NumPy | 10.088 | 0.012 |
| JAX jit (blocked GEMM) | 1.209 | 0.097 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.432 | 0.003 |
| Parakeet (comprehension) | 1.374 | 0.002 |
| Parakeet (par.* combinators) | 1.239 | 0.002 |
| Parakeet (par.map) | 1.389 | 0.002 |
| Parakeet (for loop) | 1.243 | 0.002 |
| Numba (parallel) | 3.070 | 0.003 |
| Faiss (IndexFlatL2) | 1.051 | 0.007 |
| SciPy (cKDTree) | 12.521 | 0.016 |
| scikit-learn (brute) | 18.617 | 0.021 |
| PyKeOps | 2.249 | 0.005 |
| PyTorch (cdist) | 227.573 | 0.242 |
| NumPy | 254.809 | 0.269 |
| JAX jit (blocked GEMM) | 4.775 | 0.134 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.894 | 0.005 |
| Parakeet (par.nn helpers) | 3.916 | 0.005 |
| Parakeet (comprehension) | 3.832 | 0.005 |
| Parakeet (par.* combinators) | 3.821 | 0.005 |
| Parakeet (for loop) | 3.925 | 0.006 |
| Numba (parallel) | 4.710 | 0.006 |
| PyKeOps | 4.978 | 0.006 |
| SciPy (cdist) | 77.005 | 0.075 |
| PyTorch (cdist) | 225.456 | 0.217 |
| NumPy | 280.866 | 0.296 |
| JAX jit (blocked GEMM) | 11.100 | 0.117 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.818 | 0.426 |
| Parakeet (par.nn helpers) | 1.629 | 0.412 |
| Parakeet (par.* combinators) | 1.586 | 0.536 |
| PyTorch SDPA | 528.763 | 0.589 |
| NumPy | 6.850 | 0.025 |
| JAX jit (causal SDPA) | 2.843 | 0.097 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.283 | 0.302 |
| Parakeet (par.nn helpers) | 1.263 | 0.303 |
| Parakeet (par.* combinators) | 1.286 | 0.350 |
| PyTorch (cross_entropy) | 0.514 | 0.027 |
| NumPy | 3.481 | 0.004 |
| JAX jit (blocked logsumexp) | 3.691 | 0.149 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.454 | 0.299 |
| Parakeet (comprehension) | 0.449 | 0.303 |
| Parakeet (NumPy broadcast) | 0.501 | 0.294 |
| Parakeet (for loop) | 0.512 | 0.291 |
| Numba (parallel) | 0.151 | 2.427 |
| Numba (serial) | 0.257 | 0.415 |
| PyTorch (scatter_add) | 0.442 | 0.011 |
| NumPy | 0.701 | 0.001 |
| JAX jit (segment sum) | 0.823 | 0.120 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.5 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`1e06ad659b41`](https://github.com/iskandr/parakeet/commit/1e06ad659b41ce637dde913beecbfb0a2e4616c5).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.5/benchmarks)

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
| Parakeet (planned) | 0.136 | 0.440 | 0.766 | 0.519 |
| Parakeet (source order) | 0.160 | 0.506 | 0.295 | 0.207 |
| JAX jit (factored) | 0.305 | 0.580 | 0.252 | 0.111 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.096 | 0.440 | 0.521 | 0.191 |
| Parakeet (source order) | 0.715 | 0.298 | 0.432 | 0.175 |
| JAX jit (factored) | 0.295 | 0.189 | 0.214 | 0.071 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.120 | 0.390 | 0.522 | 0.204 |
| Parakeet (source order) | 0.763 | 0.643 | 0.429 | 0.192 |
| JAX jit (factored) | 0.251 | 0.395 | 0.154 | 0.070 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.195 | 0.934 | 1.047 | 0.193 |
| Parakeet (separate projections) | 0.212 | 0.866 | 1.332 | 0.186 |
| JAX jit (factored) | 0.443 | 2.840 | 5.032 | 0.063 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.119 | Not run on this backend | 0.248 | — |
| Parakeet (NVRTC) | 0.122 | Not run on this backend | 0.094 | — |
| JAX jit | 0.356 | 0.831 | 0.087 | 0.015 |
| Parakeet (CPU) | Not run on this backend | 0.134 | — | 0.230 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.343 | 3.792 | 0.840 | 0.758 |
| JAX jit (sorted segment reductions) | 0.561 | 5.621 | 0.490 | 0.428 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.993 | 1.910 | 0.367 | 0.285 |
| JAX jit (rolling hyperplane JVP) | 2.774 | 7.514 | 0.268 | 0.304 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.278 | 1.669 | 0.620 | 0.613 |
| JAX jit (rolling hyperplanes) | 3.183 | 3.856 | 0.283 | 0.297 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.765 | 1.446 | 0.529 | 0.576 |
| Parakeet (Arrow input) | 4.016 | 7.625 | 0.324 | 0.204 |
| pandas Categorical | — | 0.048 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.117 | 1.994 | 0.233 | 0.163 |
| JAX jit (static dictionary) | 0.330 | 0.351 | 0.095 | 0.097 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.165 | 0.829 | 0.455 | 0.521 |
| JAX jit (packed gather) | 0.346 | 0.899 | 0.122 | 0.109 |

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
| Parakeet | 0.450 | 1.396 | 2.099 | 0.261 |
| PyTorch matmul | 0.045 | 77.164 | 0.225 | 0.077 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.461 | 2.131 | 1.284 | 0.265 |
| PyTorch matmul | 0.068 | 7.266 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 0.858 | 1.964 | 0.233 |
| PyTorch matmul | 0.029 | 88.234 | 0.170 | 0.086 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.492 | 1.057 | 1.394 | 0.249 |
| PyTorch matmul | 0.084 | 8.733 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.788 | 10.131 | 0.005 | 0.451 |
| PyTorch eager | 0.518 | 11.941 | 0.001 | 0.005 |
| torch.compile | 0.555 | 0.532 | 1.613 | 2.197 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 9.575 | 74.065 | 8.935 | 9.253 |
| PyTorch eager | 5.674 | 45.029 | 0.006 | 0.034 |
| torch.compile | 2.531 | 15.615 | 5.147 | 4.949 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.512 | 1.424 | 3.059 | 0.840 |
| PyTorch eager | 0.073 | 0.324 | 0.154 | 0.062 |
| torch.compile | 0.157 | 0.279 | 4.686 | 5.699 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.532 | 2.178 | 3.298 | 0.847 |
| xarray with CuPy | 0.639 | — | 0.276 | — |
| xarray with NumPy | — | 3.388 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.943 | 2.355 | 0.627 | 1.995 |
| xarray with CuPy | 0.877 | — | 0.120 | — |
| xarray with NumPy | — | 11.577 | — | 0.020 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.240 | 2.752 | 0.418 | 0.349 |
| CuPy sparse | 0.553 | — | 9.492 | — |
| SciPy sparse | — | 7.248 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.345 | 1.556 | 0.446 | 0.394 |
| CuPy | 1.659 | — | 6.016 | — |
| Parakeet (Arrow batch to result) | 1.614 | 2.656 | 0.003 | 0.002 |
| NumPy | — | 0.554 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 16.298 | 15.083 | 3.355 | 1.109 |
| CuPy | 0.895 | — | 1.139 | — |
| NumPy | — | 4.901 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.303 | 0.740 | 1.534 | 1.139 |
| CuPy | 0.956 | — | 1.852 | — |
| NumPy | — | 10.000 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.413 | 0.707 | 0.577 | 0.718 |
| CuPy | 0.472 | — | 1.117 | — |
| NumPy | — | 0.755 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.183 | 0.831 | 1.521 | 0.501 |
| CuPy | 0.336 | — | 0.278 | — |
| NumPy | — | 0.560 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.421 | 1.230 | 0.765 | 0.867 |
| CuPy | 0.950 | — | 0.096 | — |
| NumPy | — | 1.351 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.215 | 0.409 | 0.932 | 0.289 |
| CuPy | 0.147 | — | 0.293 | — |
| NumPy | — | 0.387 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.307 | 0.275 | 0.237 | 0.181 |
| RDKit bulk (CPU) | 0.027 | 0.030 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.517 | 9.652 | 0.010 | 0.010 |
| RDKit parse and bulk (CPU) | 5.597 | 6.185 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.5/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.189 | 0.813 | 0.574 | 0.611 |
| JAX ragged_dot | 0.425 | 5.606 | 3.677 | 0.153 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 0.349 | 0.257 | 0.218 |
| CuPy | 0.397 | — | 0.676 | — |
| NumPy | — | 1.670 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.202 | 0.291 | 0.211 | 0.182 |
| CuPy | 0.285 | — | 0.193 | — |
| NumPy | — | 0.980 | — | 0.001 |

<!-- end measurements -->
