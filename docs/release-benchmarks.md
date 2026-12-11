# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.12 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.12) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.745 | 445.309 | 0.972 | 1.518 |
| Parakeet (comprehension) | 29.532 | 458.423 | 0.278 | 0.987 |
| Parakeet (par.* combinators) | 31.431 | 387.281 | 0.711 | 0.876 |
| Parakeet (par.map) | 29.525 | 438.611 | 0.272 | 0.855 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.308 | — | 0.209 | — |
| torch.compile | 17.829 | — | 4.761 | — |
| torch.compile (broadcast) | 73.853 | — | 6.666 | — |
| JAX jit | 130.241 | — | 0.332 | — |
| JAX jit (blocked GEMM) | 24.492 | 938.792 | 1.986 | 0.864 |
| Faiss (IndexFlatL2) | 16.059 | 1,694.556 | 0.091 | 2.036 |
| PyKeOps | 42.701 | 1,207.371 | 0.180 | 7.893 |
| Numba (parallel) | — | 1,758.425 | — | 2.978 |
| SciPy (cKDTree) | — | 3,587.499 | — | 3.698 |
| scikit-learn (brute) | — | 10,463.427 | — | 11.056 |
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
| Parakeet (NumPy style) · untiled | 8.947 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.411 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.038 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.461 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.197 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.516 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.193 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.527 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.894 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.754 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.336 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.726 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.129 | 1,768.614 | 1.806 | 2.449 |
| Parakeet (par.nn helpers) | 68.303 | 1,942.087 | 0.315 | 2.244 |
| Parakeet (comprehension) | 68.028 | 1,761.206 | 0.968 | 2.275 |
| Parakeet (par.* combinators) | 68.109 | 1,797.474 | 0.307 | 2.001 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.628 | — | 0.088 | — |
| torch.compile | 34.344 | — | 3.400 | — |
| torch.compile (broadcast) | 91.128 | — | 2.905 | — |
| JAX jit | 148.307 | — | 7.742 | — |
| JAX jit (blocked GEMM) | 48.885 | 4,493.047 | 1.257 | 5.534 |
| PyKeOps | 46.528 | 2,394.714 | 0.133 | 8.501 |
| Numba (parallel) | — | 2,327.245 | — | 4.076 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 24.034 | 464.862 | 2.660 | 1.170 |
| Parakeet (par.nn helpers) | 19.955 | 491.054 | 0.230 | 1.312 |
| Parakeet (par.* combinators) | 14.899 | 476.427 | 2.586 | 1.511 |
| CuPy | 122.830 | — | 4.114 | — |
| PyTorch SDPA | 12.462 | 120,862.937 | 0.063 | 127.699 |
| torch.compile | 12.506 | — | 0.095 | — |
| JAX jit | 22.259 | — | 2.928 | — |
| JAX jit (causal SDPA) | 22.253 | 1,979.811 | 0.495 | 2.156 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.627 | 21.891 | 0.397 | 0.327 |
| Parakeet (comprehension) | 13.324 | 23.152 | 0.336 | 0.337 |
| Parakeet (NumPy broadcast) | 13.331 | 21.332 | 0.260 | 0.321 |
| Parakeet (for loop) | 13.332 | 18.686 | 0.293 | 0.322 |
| CuPy | 26.329 | — | 0.755 | — |
| PyTorch (scatter_add) | 26.323 | 75.111 | 0.060 | 0.101 |
| torch.compile | 13.195 | — | 0.833 | — |
| JAX jit | 16.246 | — | 0.154 | — |
| JAX jit (segment sum) | 25.222 | 89.327 | 0.141 | 0.179 |
| Numba (parallel) | — | 28.509 | — | 3.681 |
| Numba (serial) | — | 49.366 | — | 0.442 |
| NumPy | — | 145.891 | — | 0.129 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 105.999 | Not run on this backend | 1.303 | — |
| Parakeet (BFS->DFS, CUDA) | 112.107 | Not run on this backend | 1.099 | — |
| XGBoost (CUDA hist, 1 tree) | 4.875 | — | 0.057 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 26.196 | — | 1.033 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 15.172 | — | 1.175 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 26.216 | — | 1.004 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 13.426 | — | 1.313 |
| scikit-learn (HistGB) | — | 78.719 | — | 0.112 |
| LightGBM (1 tree) | — | 4.376 | — | 0.037 |
| XGBoost (hist, 1 tree) | — | 3.414 | — | 0.018 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.131 | Not run on this backend | 0.068 | — |
| Parakeet (BFS->DFS, CUDA) | 70.294 | Not run on this backend | 0.072 | — |
| XGBoost (CUDA hist, 1 tree) | 7.895 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.871 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.952 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.434 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.445 | — | 0.007 |
| scikit-learn (HistGB) | — | 61.435 | — | 0.075 |
| LightGBM (1 tree) | — | 7.199 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 3.143 | — | 0.028 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.643 | 2,263.685 | 1.594 | 2.977 |
| Parakeet (par.nn helpers) | 37.515 | 2,161.712 | 0.218 | 2.342 |
| Parakeet (par.* combinators) | 37.400 | 2,348.454 | 0.522 | 2.687 |
| CuPy | 74.858 | — | 0.536 | — |
| PyTorch (cross_entropy) | 19.392 | 883.296 | 0.022 | 0.985 |
| torch.compile | 11.673 | — | 1.619 | — |
| JAX jit | 15.354 | — | 4.460 | — |
| JAX jit (blocked logsumexp) | 21.373 | 2,855.985 | 0.668 | 2.305 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.327 | 28.203 | 0.438 | 0.183 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.315 | 45.813 | 8.098 | 8.760 | 6.8e-08 | 9.9e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.210 | 37.178 | 4.198 | 7.856 | 4.8e-08 | 1e-07 | 98 |
| Parakeet NumPy functional TF32 | 1.954 | Not run on this backend | 6.570 | — | 7.2e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 1.952 | Not run on this backend | 4.167 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 2.422 | 66.383 | 11.262 | 25.372 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.643 | — | 4.035 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.638 | — | 6.944 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.386 | 34.044 | 14.467 | 1.429 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.948 | — | 4.849 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.057 | 229.549 | 0.026 | 0.733 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.726 | 470.137 | 8.003 | 16.812 | 2.2e-07 | 2e-07 | 202 |
| Parakeet par.nn.Module FP32 | 13.333 | 352.316 | 5.723 | 14.181 | 2e-07 | 1.7e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.283 | Not run on this backend | 5.555 | — | 7.7e-05 (1 outlier leaf) | — | 202 |
| Parakeet par.nn.Module TF32 | 6.140 | Not run on this backend | 4.006 | — | 7.7e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.291 | 147.839 | 8.136 | 14.466 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.919 | — | 6.307 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.034 | — | 7.037 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.960 | 269.859 | 23.312 | 1.411 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.962 | — | 6.439 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.662 | 1,112.475 | 0.057 | 1.886 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 51.577 | 1,964.318 | 7.597 | 29.074 | 1.7e-07 | 1.1e-07 | 295 |
| Parakeet par.nn.Module FP32 | 51.405 | 1,528.612 | 7.389 | 27.782 | 1.9e-07 | 1.1e-07 | 268 |
| Parakeet NumPy functional TF32 | 20.849 | Not run on this backend | 5.753 | — | 8.2e-05 (4 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 24.650 | Not run on this backend | 4.886 | — | 8.2e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.090 | 853.849 | 10.805 | 19.020 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.856 | — | 8.994 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.444 | — | 8.917 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 43.645 | 1,232.697 | 24.178 | 2.692 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.470 | — | 7.384 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.12/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.275 | 0.497 |
| Parakeet TF32 PTX | 5.714 | 13.794 |
| Parakeet TF32 NVRTC | 6.087 | 10.435 |
| Parakeet TF32 nvcc | 6.847 | 10.084 |
| torch.compile FP32 | 10.038 | 1.530 |
| torch.compile TF32 | 3.711 | 0.478 |
| torch.compile SDPA TF32 | 3.785 | 0.447 |
| JAX jit FP32 | 10.938 | 20.835 |
| JAX jit TF32 | 6.050 | 6.523 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.483 | 1,298.253 | 0.522 | 3.271 |
| Parakeet (2D comprehension) | 24.856 | 1,217.350 | 0.285 | 1.473 |
| PyTorch (CUDA eager) | 301.943 | — | 0.364 | — |
| PyTorch (CUDA torch.compile) | 16.340 | — | 76.599 | — |
| JAX (CUDA jit) | 28.705 | — | 4.286 | — |
| Numba (parallel) | — | 1,159.019 | — | 2.041 |
| PyTorch (shifted stencil) | — | 18,189.485 | — | 20.408 |
| JAX (jit shifted stencil) | — | 2,639.848 | — | 3.417 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.572 | 953.209 | 2.131 | 1.772 |
| Parakeet (online parfor, O(N) mem) | 848.040 | 1,156.211 | 1.246 | 1.876 |
| PyTorch (CUDA eager) | 46.380 | — | 0.298 | — |
| PyTorch (CUDA torch.compile) | 16.063 | — | 18.651 | — |
| JAX (CUDA jit) | 12.411 | — | 4.237 | — |
| SciPy (cdist + logsumexp) | — | 23,204.529 | — | 23.502 |
| Numba (parallel online) | — | 1,056.296 | — | 3.501 |
| PyTorch (cdist + logsumexp) | — | 3,170.777 | — | 2.851 |
| JAX (jit + logsumexp) | — | 1,810.274 | — | 1.476 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.936 | 656.811 | 0.237 | 0.846 |
| Parakeet (NumPy vectorized) | 11.634 | 683.879 | 0.481 | 1.168 |
| PyTorch (CUDA eager) | 873.770 | — | 0.877 | — |
| JAX (CUDA jit) | 34.581 | — | 0.156 | — |
| NumPy (vectorized RK4) | — | 46,726.754 | — | 51.131 |
| Numba (parallel) | — | 618.564 | — | 1.581 |
| PyTorch (vectorized RK4) | — | 11,694.856 | — | 10.064 |
| JAX (jit + fori_loop) | — | 5,322.933 | — | 5.588 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.339 | 1,148.495 | 1.365 | 1.585 |
| Parakeet (par.value_and_grad) | 67.122 | 4,341.174 | 0.701 | 4.375 |
| Parakeet (closed-form grad) | 67.430 | 4,165.252 | 0.583 | 4.480 |
| PyTorch (CUDA autograd) | 35.193 | — | 0.128 | — |
| JAX (CUDA jit + value_and_grad) | 31.207 | — | 0.331 | — |
| NumPy (vectorized GD) | — | 3,254.155 | — | 3.956 |
| Numba (parallel) | — | 138.806 | — | 1.607 |
| PyTorch (autograd GD) | — | 6,016.921 | — | 7.120 |
| JAX (jit + value_and_grad) | — | 4,986.592 | — | 5.111 |
| scikit-learn (L-BFGS solver) | — | 714.774 | — | 0.647 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.172 | 29.340 | 0.275 | 0.811 |
| JAX (sorted segment sum) | 6.598 | — | 0.147 | — |
| Parakeet (comprehension) | Not run on this backend | 24.490 | — | 0.329 |
| Parakeet (loop, 1T) | Not run on this backend | 25.464 | — | 0.355 |
| SciPy (scipy.sparse CSR) | — | 56.486 | — | 0.059 |
| Numba (parallel) | — | 21.948 | — | 1.131 |
| PyTorch (sparse CSR mm) | — | 23.317 | — | 0.050 |
| JAX (jit segment_sum) | — | 171.014 | — | 0.429 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.090 | 1.633 | 0.313 | 0.335 |
| JAX (batched anti-diagonals) | 3.748 | — | 0.127 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.707 | — | 0.289 |
| Numba (parallel) | — | 0.939 | — | 1.380 |
| NumPy (anti-diagonal batched) | — | 1,111.153 | — | 1.147 |
| PyTorch (anti-diagonal batched) | — | 205.873 | — | 0.240 |
| JAX (vmap + lax.scan) | — | 61.803 | — | 0.416 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.668 | 2.552 | 0.342 | 0.298 |
| JAX (jit + lax.scan) | 2.976 | 42.395 | 0.149 | 0.261 |
| NumPy (batched vectorized) | — | 379.366 | — | 0.404 |
| Numba (parallel) | — | 2.176 | — | 1.804 |
| PyTorch (batched vectorized) | — | 121.383 | — | 0.118 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.178 | 3.680 | 0.393 | 2.307 |
| Parakeet (par.map) | 0.172 | Not run on this backend | 0.228 | — |
| Parakeet (comprehension) | 0.169 | 3.911 | 0.216 | 0.218 |
| PyTorch (torch.compile) | 0.128 | — | 2.128 | — |
| PyTorch (eager) | 0.659 | — | 0.051 | — |
| JAX (jit) | 0.267 | — | 0.140 | — |
| Parakeet (par operators) | Not run on this backend | 3.912 | — | 0.224 |
| Parakeet (loop, 1T) | Not run on this backend | 3.965 | — | 0.221 |
| NumPy (broadcast) | — | 118.400 | — | 0.134 |
| Numba (parallel) | — | 2.090 | — | 1.185 |
| Numba (1T) | — | 93.554 | — | 0.359 |
| PyTorch (CPU) | — | 1,282.197 | — | 1.446 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.156 | Not run on this backend | 0.188 | — |
| Parakeet (comprehension) | 0.159 | 3.856 | 0.218 | 0.209 |
| JAX (jit) | 4.224 | — | 0.094 | — |
| Parakeet (par operators) | Not run on this backend | 3.905 | — | 0.210 |
| Parakeet (loop, 1T) | Not run on this backend | 94.065 | — | 0.265 |
| NumPy (vectorized) | — | 1,200.731 | — | 0.747 |
| Numba (parallel) | — | 6.952 | — | 0.685 |
| Numba (1T) | — | 89.546 | — | 0.313 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.379 | Not run on this backend | 0.411 | — |
| Parakeet (NumPy) | 0.381 | 1.156 | 0.386 | 0.249 |
| Parakeet (comprehension) | 0.378 | 1.157 | 0.397 | 0.279 |
| PyTorch (torch.compile) | 0.477 | — | 0.959 | — |
| JAX (jit) | 0.456 | — | 1.625 | — |
| Parakeet (par operators) | Not run on this backend | 1.237 | — | 0.255 |
| Parakeet (loop, 1T) | Not run on this backend | 20.621 | — | 0.331 |
| NumPy (broadcast) | — | 1,040.448 | — | 1.019 |
| Numba (parallel) | — | 1.981 | — | 0.578 |
| PyTorch (broadcast) | — | 359.755 | — | 0.326 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.481 | 8.076 | 0.311 | 0.386 |
| Parakeet (par.parfor) | 0.458 | Not run on this backend | 0.252 | — |
| Parakeet (comprehension) | 0.640 | 16.445 | 0.354 | 0.404 |
| PyTorch (torch.compile) | 0.277 | — | 2.596 | — |
| JAX (jit) | 2.089 | — | 0.063 | — |
| Parakeet (par operators) | Not run on this backend | 11.818 | — | 0.316 |
| Parakeet (loop, 1T) | Not run on this backend | 17.999 | — | 0.339 |
| NumPy (slicing) | — | 34.129 | — | 0.037 |
| Numba (parallel) | — | 2.477 | — | 0.569 |
| PyTorch (conv2d) | — | 68.778 | — | 0.155 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.412 | Not run on this backend | 0.360 | — |
| JAX (associative_scan) | 0.777 | — | 1.218 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.443 | — | 0.302 |
| Parakeet (SciPy lfilter) | Not run on this backend | 20.155 | — | 0.408 |
| Parakeet (1T) | Not run on this backend | 35.242 | — | 0.229 |
| SciPy (lfilter) | — | 69.118 | — | 0.070 |
| Numba (1T) | — | 27.832 | — | 0.167 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.430 | 14.291 | 0.695 | 0.585 |
| Parakeet (comprehension) | 1.499 | 14.738 | 0.625 | 0.575 |
| PyTorch (torch.compile) | 0.360 | — | 1.593 | — |
| JAX (jit) | 0.812 | — | 0.422 | — |
| Parakeet (loop, 1T) | Not run on this backend | 91.902 | — | 0.447 |
| NumPy (matmul + add.at) | — | 142.960 | — | 0.144 |
| Numba (parallel) | — | 9.721 | — | 3.458 |
| PyTorch (cdist + scatter) | — | 293.982 | — | 0.311 |
| scikit-learn (KMeans, 1 iter) | — | 62.220 | — | 0.109 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.12/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.462 | Not run on this backend | 0.419 | — |
| Parakeet (Biotite sequences to score) | 14.655 | 4.065 | 0.568 | 0.582 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.929 | — | 0.372 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.367 | — | 0.595 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.129 | — | 0.755 |
| Biopython (C PairwiseAligner) | — | 16.629 | — | 0.019 |
| Biotite (Cython align_optimal) | — | 25.987 | — | 0.028 |
| parasail (C SIMD) | — | 13.909 | — | 0.015 |
| Numba (parallel) | — | 0.405 | — | 1.380 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.155 | Not run on this backend | 0.667 | — |
| Parakeet (list[str] to result) | 3.956 | 1.846 | 0.516 | 0.352 |
| Parakeet (pandas Arrow strings to result) | 3.820 | 1.494 | 0.293 | 0.353 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.678 | — | 0.805 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.014 | — | 0.323 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.544 | — | 0.278 |
| edlib (C++ Myers) | — | 8.464 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.297 | — | 0.006 |
| Numba (parallel) | — | 0.143 | — | 2.858 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.295 | Not run on this backend | 1.340 | — |
| PyTorch (torch.compile float32) | 0.745 | — | 1.845 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 30.031 | — | 2.469 |
| Parakeet (tiled, 1T) | Not run on this backend | 57.000 | — | 0.485 |
| Parakeet (naive loop, 1T) | Not run on this backend | 61.277 | — | 0.254 |
| RDKit (C++ BulkTanimoto) | — | 331.253 | — | 0.326 |
| Numba (parallel) | — | 2.375 | — | 0.891 |
| SciPy (cdist jaccard) | — | 8,307.270 | — | 8.478 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.781 | Not run on this backend | 3.771 | — |
| Parakeet (comprehension) | 0.805 | Not run on this backend | 3.830 | — |
| Parakeet (Biotite atoms to result) | 1.613 | Not run on this backend | 3.629 | — |
| PyTorch (batched SVD) | 1.540 | 8.982 | 0.662 | 0.113 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.017 | — | 3.393 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.888 | — | 2.686 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.307 | — | 2.614 |
| NumPy (batched SVD) | — | 26.698 | — | 0.028 |
| Biotite (batched f32) | — | 26.065 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.040 | — | 3.152 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.357 | Not run on this backend | 0.227 | — |
| PyTorch (scatter_add) | 0.812 | — | 0.025 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 24.178 | — | 0.320 |
| Parakeet (scatter, 1T) | Not run on this backend | 23.887 | — | 0.242 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.647 | — | 0.218 |
| NumPy (6× bincount) | — | 33.587 | — | 0.040 |
| Numba (1T) | — | 7.478 | — | 0.268 |
| Numba (parallel) | — | 97.533 | — | 3.352 |
| PyTorch (scatter) | — | 31.710 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.110 | 1.860 | 0.522 | 0.399 |
| Parakeet (par.parfor) | 0.125 | 1.072 | 0.316 | 0.280 |
| Parakeet (NumPy) | 0.348 | 5.419 | 1.160 | 1.549 |
| Parakeet (Biotite atoms to result) | 1.522 | Not run on this backend | 3.688 | — |
| PyTorch (torch.compile) | 0.072 | — | 1.308 | — |
| JAX (jit) | 0.229 | — | 0.308 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.083 | — | 0.273 |
| NumPy (broadcast) | — | 33.631 | — | 0.040 |
| Biotite (dihedral) | — | 42.150 | — | 0.043 |
| Numba (parallel) | — | 0.375 | — | 0.942 |
| PyTorch (vectorized) | — | 10.762 | — | 0.032 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.059 | — | 4.367 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.450 | Not run on this backend | 0.371 | — |
| Parakeet (filter_pairs) | 2.858 | Not run on this backend | 0.441 | — |
| Parakeet (Biotite atoms to result) | 5.095 | 4.499 | 0.338 | 0.353 |
| PyTorch (cdist + nonzero) | 0.828 | — | 0.033 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.483 | — | 0.882 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.793 | — | 0.291 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.830 | — | 0.280 |
| Parakeet (loop, 1T) | Not run on this backend | 18.261 | — | 0.293 |
| SciPy (cKDTree.query_pairs) | — | 5.806 | — | 0.010 |
| Biotite (CellList) | — | 7.862 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 1.481 | — | 1.300 |
| SciPy (cdist full matrix) | — | 125.231 | — | 0.145 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 78.285 | 187.704 | 0.591 | 0.657 |
| Parakeet (FASTQ text pairs to result) | 122.668 | 198.054 | 0.598 | 0.710 |
| Parakeet (read comprehension) | Not run on this backend | 197.565 | — | 0.736 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 571.407 | — | 0.973 |
| Numba (parallel rolling) | — | 554.111 | — | 5.060 |
| Biotite (KmerAlphabet) | — | 6,561.685 | — | 12.233 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.817 | Not run on this backend | 0.727 | — |
| Parakeet (list[str] to result) | 7.487 | 3.915 | 0.233 | 0.204 |
| Parakeet (packed, multicore) | Not run on this backend | 1.082 | — | 0.639 |
| Parakeet (packed, 1T) | Not run on this backend | 9.292 | — | 0.533 |
| Numba (same unitig scoring, parallel) | — | 0.302 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.494 | Not run on this backend | 0.754 | — |
| Parakeet (list[str] to abundance) | 43.137 | 56.101 | 0.962 | 0.964 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 10.209 | — | 0.814 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 148.374 | — | 0.794 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.874 | — | 0.712 |
| Numba (parallel EC + EM) | — | 11.970 | — | 5.281 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.181 | 4.183 | 1.848 | 1.193 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.925 | — | 2.023 |
| Parakeet (1T) | Not run on this backend | 25.742 | — | 0.031 |
| Numba (parallel, 32T) | — | 12.067 | — | 13.848 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,226.000 | — | 2.206 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.331 | 1.914 | 0.700 | 0.798 |
| Parakeet (pandas, dense keys) | 1.365 | 2.269 | 0.401 | 1.152 |
| Parakeet (SeriesGroupBy .agg) | 1.368 | 2.167 | 0.268 | 0.619 |
| Parakeet (pandas, dynamic keys) | 8.808 | 15.448 | 0.744 | 1.166 |
| Parakeet (direct pd.DataFrame) | 9.096 | 20.235 | 0.527 | 1.147 |
| pandas (eager) | — | 26.555 | — | 0.038 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 44.438 | 76.469 | 0.901 | 1.601 |
| Parakeet (direct pd.DataFrame) | 43.201 | 76.950 | 0.778 | 1.576 |
| pandas (eager) | — | 49.536 | — | 0.041 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.361 | 21.330 | 0.609 | 1.379 |
| Parakeet (direct pd.DataFrame) | 16.156 | 24.786 | 0.462 | 0.877 |
| pandas (eager) | — | 8.648 | — | 0.016 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.004 | 2.091 | 0.305 | 0.427 |
| Parakeet (direct pd.DataFrame) | 1.639 | 3.241 | 0.199 | 0.339 |
| pandas (eager) | — | 5.308 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.286 | 2.286 | 0.517 | 1.063 |
| Parakeet (direct pd.Series) | 7.548 | 2.434 | 0.373 | 0.680 |
| pandas (eager) | — | 22.186 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.445 | 5.582 | 0.486 | 0.611 |
| Parakeet (direct pd.Series) | 10.903 | 5.914 | 0.340 | 0.405 |
| pandas (eager) | — | 43.952 | — | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.070 | 1.636 | 0.294 | 0.501 |
| Parakeet (direct pd.Series Arrow) | 1.321 | 1.813 | 0.194 | 0.315 |
| pandas (eager, object str) | — | 19.005 | — | 0.027 |
| pandas (eager, pyarrow str) | — | 18.875 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.857 | 8.736 | 0.381 | 0.682 |
| Parakeet (direct pd.Series Float64) | 7.689 | 10.479 | 0.290 | 0.412 |
| pandas (eager) | — | 28.269 | — | 0.032 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.295 | 2.443 | 0.239 | 0.380 |
| Parakeet (direct pd.DataFrame) | 1.732 | 2.953 | 0.176 | 0.335 |
| pandas (eager) | — | 22.208 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.969 | 0.264 | 0.186 | 0.250 |
| Python class + NumPy (eager) | — | 1.355 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.587 | 2.141 | 0.160 | 0.194 |
| Parakeet (Alphabet LUT) | 1.725 | 0.929 | 0.153 | 0.194 |
| Parakeet (loop) | 1.180 | Not run on this backend | 0.162 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.391 | — | 0.240 |
| NumPy (broadcast) | — | 5.951 | — | 0.006 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.496 | 1.577 | 0.908 | 1.416 |
| pandas (eager) | — | 0.439 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.015 | 0.736 | 0.207 | 0.275 |
| pandas (eager) | — | 0.926 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.396 | 1.755 | 0.238 | 0.344 |
| pandas (eager) | — | 4.518 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.017 | 1.690 | 0.268 | 0.457 |
| pandas (eager) | — | 5.852 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.433 | 0.885 |
| Parakeet (comprehension) | 0.393 | 0.416 |
| Parakeet (par.* combinators) | 0.379 | 0.440 |
| Parakeet (par.map) | 0.395 | 0.421 |
| Parakeet (for loop) | 0.359 | 0.441 |
| Numba (parallel) | 0.048 | 1.350 |
| Faiss (IndexFlatL2) | 0.072 | 0.004 |
| SciPy (cKDTree) | 8.692 | 0.011 |
| scikit-learn (brute) | 1.143 | 0.019 |
| PyKeOps | 0.081 | 6.668 |
| PyTorch (cdist) | 256.780 | 0.312 |
| NumPy | 9.562 | 0.016 |
| JAX jit (blocked GEMM) | 0.611 | 0.238 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.051 | 0.409 |
| Parakeet (par.nn helpers) | 0.958 | 0.291 |
| Parakeet (comprehension) | 0.999 | 0.311 |
| Parakeet (par.* combinators) | 0.943 | 0.274 |
| Parakeet (for loop) | 0.905 | 0.293 |
| Numba (parallel) | 0.144 | 2.021 |
| PyKeOps | 5.990 | 6.706 |
| SciPy (cdist) | 1.680 | 0.009 |
| PyTorch (cdist) | 274.078 | 0.355 |
| NumPy | 10.556 | 0.013 |
| JAX jit (blocked GEMM) | 1.409 | 0.110 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.356 | 0.002 |
| Parakeet (comprehension) | 1.457 | 0.002 |
| Parakeet (par.* combinators) | 1.325 | 0.002 |
| Parakeet (par.map) | 1.401 | 0.002 |
| Parakeet (for loop) | 1.238 | 0.002 |
| Numba (parallel) | 2.969 | 0.004 |
| Faiss (IndexFlatL2) | 1.089 | 0.010 |
| SciPy (cKDTree) | 13.388 | 0.016 |
| scikit-learn (brute) | 19.414 | 0.022 |
| PyKeOps | 2.251 | 0.005 |
| PyTorch (cdist) | 270.338 | 0.290 |
| NumPy | 275.397 | 0.291 |
| JAX jit (blocked GEMM) | 5.442 | 0.109 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.231 | 0.005 |
| Parakeet (par.nn helpers) | 3.984 | 0.005 |
| Parakeet (comprehension) | 4.280 | 0.005 |
| Parakeet (par.* combinators) | 3.992 | 0.005 |
| Parakeet (for loop) | 3.977 | 0.005 |
| Numba (parallel) | 4.208 | 0.005 |
| PyKeOps | 4.657 | 0.006 |
| SciPy (cdist) | 89.814 | 0.088 |
| PyTorch (cdist) | 297.859 | 0.309 |
| NumPy | 326.688 | 0.314 |
| JAX jit (blocked GEMM) | 12.719 | 0.139 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.553 | 0.777 |
| Parakeet (par.nn helpers) | 1.685 | 0.745 |
| Parakeet (par.* combinators) | 1.653 | 0.904 |
| PyTorch SDPA | 703.477 | 0.848 |
| NumPy | 7.748 | 0.030 |
| JAX jit (causal SDPA) | 3.401 | 0.117 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.618 | 0.339 |
| Parakeet (par.nn helpers) | 1.618 | 0.337 |
| Parakeet (par.* combinators) | 1.494 | 0.424 |
| PyTorch (cross_entropy) | 0.588 | 0.030 |
| NumPy | 4.450 | 0.005 |
| JAX jit (blocked logsumexp) | 3.719 | 0.242 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.508 | 0.357 |
| Parakeet (comprehension) | 0.519 | 0.334 |
| Parakeet (NumPy broadcast) | 0.558 | 0.329 |
| Parakeet (for loop) | 0.607 | 0.330 |
| Numba (parallel) | 0.162 | 3.184 |
| Numba (serial) | 0.294 | 0.405 |
| PyTorch (scatter_add) | 0.531 | 0.005 |
| NumPy | 0.733 | 0.001 |
| JAX jit (segment sum) | 0.901 | 0.127 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.12 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`9bfc04937096`](https://github.com/iskandr/parakeet/commit/9bfc04937096c33a48d7a28d31d2d4ab34b21242).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.12/benchmarks)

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
| Parakeet (planned) | 0.128 | 0.530 | 0.655 | 0.622 |
| Parakeet (source order) | 0.125 | 0.504 | 0.265 | 0.204 |
| JAX jit (factored) | 0.165 | 0.871 | 0.154 | 0.131 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.078 | 0.527 | 0.457 | 0.218 |
| Parakeet (source order) | 0.822 | 0.304 | 0.351 | 0.195 |
| JAX jit (factored) | 0.151 | 0.268 | 0.133 | 0.084 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.085 | 0.447 | 0.461 | 0.245 |
| Parakeet (source order) | 0.898 | 0.774 | 0.374 | 0.220 |
| JAX jit (factored) | 0.163 | 0.437 | 0.103 | 0.080 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.207 | 1.227 | 0.896 | 0.215 |
| Parakeet (separate projections) | 0.208 | 1.041 | 1.234 | 0.202 |
| JAX jit (factored) | 0.295 | 3.041 | 3.237 | 0.074 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.078 | Not run on this backend | 0.182 | — |
| Parakeet (NVRTC) | 0.077 | Not run on this backend | 0.073 | — |
| JAX jit | 0.186 | 0.715 | 0.073 | 0.019 |
| Parakeet (CPU) | Not run on this backend | 0.358 | — | 0.399 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.271 | 2.881 | 0.676 | 0.830 |
| JAX jit (sorted segment reductions) | 0.443 | 5.454 | 0.293 | 0.453 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.378 | 1.931 | 0.304 | 0.316 |
| JAX jit (rolling hyperplane JVP) | 3.155 | 8.430 | 0.175 | 0.311 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.466 | 1.463 | 0.492 | 0.706 |
| JAX jit (rolling hyperplanes) | 2.767 | 4.219 | 0.167 | 0.335 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.803 | 1.231 | 0.404 | 0.637 |
| Parakeet (Arrow input) | 4.646 | 8.519 | 0.249 | 0.240 |
| pandas Categorical | — | 0.063 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.076 | 2.108 | 0.174 | 0.197 |
| JAX jit (static dictionary) | 0.157 | 0.269 | 0.068 | 0.107 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.110 | 0.761 | 0.360 | 0.603 |
| JAX jit (packed gather) | 0.157 | 1.117 | 0.085 | 0.115 |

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
| Parakeet | 0.255 | 1.447 | 1.903 | 0.290 |
| PyTorch matmul | 0.026 | 74.929 | 0.192 | 0.077 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 2.133 | 1.277 | 0.278 |
| PyTorch matmul | 0.028 | 7.289 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 1.235 | 1.765 | 0.262 |
| PyTorch matmul | 0.022 | 80.414 | 0.125 | 0.073 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.260 | 1.077 | 1.159 | 0.269 |
| PyTorch matmul | 0.028 | 8.969 | 0.001 | 0.010 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.024 | 10.600 | 0.005 | 0.474 |
| PyTorch eager | 0.201 | 12.461 | 0.001 | 0.006 |
| torch.compile | 0.217 | 0.594 | 1.093 | 2.452 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.898 | 222.581 | 9.155 | 11.509 |
| PyTorch eager | 3.215 | 62.252 | 0.004 | 0.286 |
| torch.compile | 1.516 | 45.482 | 3.324 | 5.933 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.301 | 1.807 | 2.070 | 0.987 |
| PyTorch eager | 0.045 | 0.353 | 0.098 | 0.076 |
| torch.compile | 0.057 | 0.249 | 2.551 | 7.075 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.318 | 2.189 | 2.578 | 0.909 |
| xarray with CuPy | 0.400 | — | 0.208 | — |
| xarray with NumPy | — | 3.924 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.045 | 2.060 | 0.513 | 1.927 |
| xarray with CuPy | 0.627 | — | 0.105 | — |
| xarray with NumPy | — | 10.880 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.188 | 2.819 | 0.364 | 0.356 |
| CuPy sparse | 0.378 | — | 7.264 | — |
| SciPy sparse | — | 7.705 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.309 | 1.722 | 0.404 | 0.405 |
| CuPy | 1.011 | — | 4.836 | — |
| Parakeet (Arrow batch to result) | 1.445 | 2.485 | 0.002 | 0.003 |
| NumPy | — | 0.579 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.738 | 18.201 | 2.949 | 1.072 |
| CuPy | 0.614 | — | 0.930 | — |
| NumPy | — | 4.148 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.066 | 0.601 | 1.272 | 1.204 |
| CuPy | 0.509 | — | 1.440 | — |
| NumPy | — | 10.479 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.273 | 0.818 | 0.509 | 0.630 |
| CuPy | 0.258 | — | 0.884 | — |
| NumPy | — | 0.789 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.112 | 0.790 | 1.038 | 0.523 |
| CuPy | 0.166 | — | 0.233 | — |
| NumPy | — | 0.479 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.289 | 1.794 | 0.671 | 0.864 |
| CuPy | 0.448 | — | 0.076 | — |
| NumPy | — | 1.521 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.123 | 0.559 | 0.760 | 0.287 |
| CuPy | 0.064 | — | 0.219 | — |
| NumPy | — | 0.378 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.167 | 0.189 | 0.182 | 0.207 |
| RDKit bulk (CPU) | 0.021 | 0.039 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.213 | 9.534 | 0.008 | 0.011 |
| RDKit parse and bulk (CPU) | 3.981 | 6.501 | 0.004 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.12/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.123 | 0.752 | 0.481 | 0.687 |
| JAX ragged_dot | 0.266 | 6.221 | 2.250 | 0.165 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.386 | 0.194 | 0.233 |
| CuPy | 0.224 | — | 0.509 | — |
| NumPy | — | 1.723 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.109 | 0.345 | 0.180 | 0.193 |
| CuPy | 0.136 | — | 0.147 | — |
| NumPy | — | 1.000 | — | 0.001 |

<!-- end measurements -->
