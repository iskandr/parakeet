# Release benchmarks

<a id="overview"></a>

Parakeet v1.43.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.43.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.572 | 436.130 | 0.907 | 1.251 |
| Parakeet (comprehension) | 29.428 | 415.360 | 0.795 | 0.946 |
| Parakeet (par.* combinators) | 31.451 | 354.799 | 0.613 | 0.783 |
| Parakeet (par.map) | 29.430 | 409.800 | 0.311 | 0.790 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.319 | — | 0.261 | — |
| torch.compile | 17.978 | — | 6.385 | — |
| torch.compile (broadcast) | 75.539 | — | 6.842 | — |
| JAX jit | 130.299 | — | 0.383 | — |
| JAX jit (blocked GEMM) | 24.738 | 708.319 | 2.462 | 0.876 |
| Faiss (IndexFlatL2) | 16.626 | 1,709.442 | 0.094 | 1.448 |
| PyKeOps | 42.756 | 1,215.991 | 0.202 | 7.828 |
| Numba (parallel) | — | 1,637.384 | — | 2.845 |
| SciPy (cKDTree) | — | 2,592.237 | — | 3.146 |
| scikit-learn (brute) | — | 10,079.096 | — | 10.134 |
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
| Parakeet (NumPy style) · untiled | 6.460 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.163 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.467 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.167 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.177 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.206 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.182 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.204 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.228 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.368 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.218 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.362 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.063 | 1,758.233 | 1.987 | 2.323 |
| Parakeet (par.nn helpers) | 68.032 | 1,926.034 | 0.350 | 1.994 |
| Parakeet (comprehension) | 67.653 | 1,779.808 | 1.042 | 2.167 |
| Parakeet (par.* combinators) | 68.028 | 1,774.715 | 0.344 | 2.059 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.859 | — | 0.089 | — |
| torch.compile | 35.081 | — | 4.048 | — |
| torch.compile (broadcast) | 92.542 | — | 3.347 | — |
| JAX jit | 148.325 | — | 8.027 | — |
| JAX jit (blocked GEMM) | 48.906 | 5,239.844 | 1.595 | 5.680 |
| PyKeOps | 46.533 | 2,366.950 | 0.141 | 8.571 |
| Numba (parallel) | — | 2,308.649 | — | 4.145 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 23.099 | 413.323 | 2.646 | 0.805 |
| Parakeet (par.nn helpers) | 19.361 | 410.348 | 0.274 | 0.853 |
| Parakeet (par.* combinators) | 19.618 | 403.698 | 0.327 | 0.932 |
| CuPy | 122.781 | — | 5.438 | — |
| PyTorch SDPA | 13.112 | 108,436.930 | 0.079 | 111.401 |
| torch.compile | 13.192 | — | 0.128 | — |
| JAX jit | 22.479 | — | 3.491 | — |
| JAX jit (causal SDPA) | 22.567 | 1,852.949 | 0.558 | 1.928 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.510 | 21.075 | 0.477 | 0.301 |
| Parakeet (comprehension) | 13.429 | 24.946 | 0.429 | 0.310 |
| Parakeet (NumPy broadcast) | 13.429 | 25.063 | 0.318 | 0.308 |
| Parakeet (for loop) | 13.444 | 26.143 | 0.375 | 0.304 |
| CuPy | 26.343 | — | 0.971 | — |
| PyTorch (scatter_add) | 26.345 | 69.380 | 0.067 | 0.071 |
| torch.compile | 13.221 | — | 1.010 | — |
| JAX jit | 14.185 | — | 0.174 | — |
| JAX jit (segment sum) | 25.379 | 62.055 | 0.154 | 0.146 |
| Numba (parallel) | — | 23.895 | — | 2.443 |
| Numba (serial) | — | 45.596 | — | 0.593 |
| NumPy | — | 121.337 | — | 0.122 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 89.899 | Not run on this backend | 1.382 | — |
| Parakeet (BFS->DFS, CUDA) | 90.104 | Not run on this backend | 1.214 | — |
| XGBoost (CUDA hist, 1 tree) | 4.463 | — | 0.062 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 14.114 | — | 0.759 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.104 | — | 0.919 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 17.558 | — | 0.931 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.286 | — | 1.099 |
| scikit-learn (HistGB) | — | 113.296 | — | 0.168 |
| LightGBM (1 tree) | — | 22.103 | — | 0.048 |
| XGBoost (hist, 1 tree) | — | 9.040 | — | 0.023 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 51.076 | Not run on this backend | 0.051 | — |
| Parakeet (BFS->DFS, CUDA) | 51.042 | Not run on this backend | 0.051 | — |
| XGBoost (CUDA hist, 1 tree) | 4.377 | — | 0.005 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 7.260 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.008 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.320 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.613 | — | 0.005 |
| scikit-learn (HistGB) | — | 90.259 | — | 0.107 |
| LightGBM (1 tree) | — | 20.580 | — | 0.045 |
| XGBoost (hist, 1 tree) | — | 10.230 | — | 0.018 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.517 | 2,298.698 | 1.791 | 2.620 |
| Parakeet (par.nn helpers) | 37.506 | 2,289.980 | 0.255 | 2.464 |
| Parakeet (par.* combinators) | 37.423 | 2,286.876 | 0.600 | 2.556 |
| CuPy | 74.829 | — | 0.661 | — |
| PyTorch (cross_entropy) | 19.628 | 855.968 | 0.022 | 0.922 |
| torch.compile | 12.756 | — | 1.928 | — |
| JAX jit | 16.600 | — | 4.862 | — |
| JAX jit (blocked logsumexp) | 21.685 | 1,621.613 | 0.883 | 1.706 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.631 | 157.731 | 0.525 | 0.258 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 3.586 | 42.763 | 9.479 | 11.073 | 1.1e-07 | 9.2e-08 | 72 |
| Parakeet par.nn.Module FP32 | 4.401 | 42.212 | 7.474 | 10.331 | 9.5e-08 | 1.2e-07 | 86 |
| Parakeet NumPy functional TF32 | 2.922 | Not run on this backend | 10.060 | — | 7.7e-05 | — | 95 |
| Parakeet par.nn.Module TF32 | 3.519 | Not run on this backend | 10.101 | — | 7.8e-05 | — | 94 |
| torch.compile FP32 | 2.841 | 80.800 | 12.092 | 27.724 | 5e-08 | 1e-07 | — |
| torch.compile TF32 | 2.919 | — | 4.428 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 3.045 | — | 7.613 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 1.894 | 34.018 | 16.682 | 1.359 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.651 | — | 5.280 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.474 | 452.798 | 0.025 | 0.639 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 25.847 | 364.443 | 12.063 | 19.508 | 2.6e-07 | 2e-07 | 126 |
| Parakeet par.nn.Module FP32 | 27.676 | 424.042 | 7.908 | 17.904 | 2.1e-07 | 2.2e-07 | 148 |
| Parakeet NumPy functional TF32 | 7.367 | Not run on this backend | 18.733 | — | 7.9e-05 (1 outlier leaf) | — | 142 |
| Parakeet par.nn.Module TF32 | 8.484 | Not run on this backend | 9.312 | — | 7.9e-05 | — | 164 |
| torch.compile FP32 | 8.363 | 313.314 | 9.449 | 12.779 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.660 | — | 7.098 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 4.927 | — | 7.820 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.496 | 293.472 | 29.072 | 1.218 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.532 | — | 7.052 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.057 | 1,606.368 | 0.054 | 2.241 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 100.890 | 2,106.246 | 10.425 | 34.625 | 2.5e-07 | 1.3e-07 | 183 |
| Parakeet par.nn.Module FP32 | 103.428 | 2,319.841 | 10.258 | 35.962 | 2.4e-07 | 1.2e-07 | 215 |
| Parakeet NumPy functional TF32 | 26.292 | Not run on this backend | 6.560 | — | 8.2e-05 (4 outlier leaves) | — | 195 |
| Parakeet par.nn.Module TF32 | 28.881 | Not run on this backend | 5.982 | — | 8.2e-05 (4 outlier leaves) | — | 227 |
| torch.compile FP32 | 44.387 | 1,359.832 | 12.922 | 20.476 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.675 | — | 9.991 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.847 | — | 10.129 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.484 | 1,296.506 | 28.994 | 2.758 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.742 | — | 7.919 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.43.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.884 | 0.645 |
| Parakeet TF32 PTX | 8.791 | 30.187 |
| Parakeet TF32 NVRTC | 7.523 | 25.452 |
| Parakeet TF32 nvcc | 7.631 | 24.968 |
| torch.compile FP32 | 8.400 | 16.262 |
| torch.compile TF32 | 5.879 | 9.826 |
| torch.compile SDPA TF32 | 5.969 | 9.683 |
| JAX jit FP32 | 10.840 | 32.042 |
| JAX jit TF32 | 6.660 | 9.480 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.371 | 1,292.105 | 0.556 | 2.913 |
| Parakeet (2D comprehension) | 24.794 | 1,029.587 | 0.381 | 1.288 |
| PyTorch (CUDA eager) | 301.616 | — | 0.429 | — |
| PyTorch (CUDA torch.compile) | 19.271 | — | 102.577 | — |
| JAX (CUDA jit) | 29.721 | — | 7.266 | — |
| Numba (parallel) | — | 1,004.625 | — | 1.868 |
| PyTorch (shifted stencil) | — | 15,016.400 | — | 15.483 |
| JAX (jit shifted stencil) | — | 2,384.558 | — | 3.227 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 27.196 | 775.791 | 2.481 | 1.296 |
| Parakeet (online parfor, O(N) mem) | 857.326 | 1,178.549 | 1.477 | 1.595 |
| PyTorch (CUDA eager) | 46.452 | — | 0.321 | — |
| PyTorch (CUDA torch.compile) | 16.067 | — | 29.637 | — |
| JAX (CUDA jit) | 12.317 | — | 3.848 | — |
| SciPy (cdist + logsumexp) | — | 22,991.376 | — | 24.369 |
| Numba (parallel online) | — | 1,205.574 | — | 3.496 |
| PyTorch (cdist + logsumexp) | — | 3,022.095 | — | 3.239 |
| JAX (jit + logsumexp) | — | 1,682.848 | — | 1.833 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.508 | 636.491 | 0.323 | 0.888 |
| Parakeet (NumPy vectorized) | 9.568 | 644.664 | 0.510 | 0.990 |
| PyTorch (CUDA eager) | 870.562 | — | 0.871 | — |
| JAX (CUDA jit) | 34.559 | — | 0.218 | — |
| NumPy (vectorized RK4) | — | 28,360.969 | — | 33.370 |
| Numba (parallel) | — | 593.897 | — | 1.174 |
| PyTorch (vectorized RK4) | — | 45,797.725 | — | 38.926 |
| JAX (jit + fori_loop) | — | 5,074.717 | — | 5.575 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 736.922 | 1,169.214 | 1.485 | 1.537 |
| Parakeet (par.value_and_grad) | 70.190 | 3,479.276 | 0.913 | 4.073 |
| Parakeet (closed-form grad) | 68.808 | 2,522.817 | 0.850 | 3.498 |
| PyTorch (CUDA autograd) | 35.709 | — | 0.124 | — |
| JAX (CUDA jit + value_and_grad) | 31.236 | — | 0.600 | — |
| NumPy (vectorized GD) | — | 1,814.618 | — | 1.769 |
| Numba (parallel) | — | 963.401 | — | 2.483 |
| PyTorch (autograd GD) | — | 7,715.876 | — | 6.302 |
| JAX (jit + value_and_grad) | — | 3,821.349 | — | 5.241 |
| scikit-learn (L-BFGS solver) | — | 487.090 | — | 0.507 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.558 | 21.144 | 0.378 | 0.976 |
| JAX (sorted segment sum) | 6.639 | — | 0.207 | — |
| Parakeet (comprehension) | Not run on this backend | 24.933 | — | 0.340 |
| Parakeet (loop, 1T) | Not run on this backend | 28.346 | — | 0.389 |
| SciPy (scipy.sparse CSR) | — | 56.653 | — | 0.060 |
| Numba (parallel) | — | 25.073 | — | 1.274 |
| PyTorch (sparse CSR mm) | — | 75.977 | — | 0.110 |
| JAX (jit segment_sum) | — | 171.842 | — | 0.664 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.671 | 1.652 | 0.392 | 0.264 |
| JAX (batched anti-diagonals) | 4.750 | — | 0.178 | — |
| Parakeet (loop, 1T) | Not run on this backend | 32.382 | — | 0.281 |
| Numba (parallel) | — | 1.782 | — | 1.121 |
| NumPy (anti-diagonal batched) | — | 1,075.335 | — | 1.083 |
| PyTorch (anti-diagonal batched) | — | 698.165 | — | 0.731 |
| JAX (vmap + lax.scan) | — | 63.023 | — | 0.432 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.466 | 3.733 | 0.452 | 0.317 |
| JAX (jit + lax.scan) | 3.679 | 37.253 | 0.168 | 0.267 |
| NumPy (batched vectorized) | — | 397.010 | — | 0.396 |
| Numba (parallel) | — | 2.578 | — | 1.804 |
| PyTorch (batched vectorized) | — | 141.367 | — | 0.143 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.248 | 3.860 | 0.412 | 1.876 |
| Parakeet (par.map) | 0.242 | Not run on this backend | 0.309 | — |
| Parakeet (comprehension) | 0.243 | 3.955 | 0.294 | 0.215 |
| PyTorch (torch.compile) | 0.147 | — | 3.163 | — |
| PyTorch (eager) | 0.671 | — | 0.065 | — |
| JAX (jit) | 0.404 | — | 0.204 | — |
| Parakeet (par operators) | Not run on this backend | 3.972 | — | 0.218 |
| Parakeet (loop, 1T) | Not run on this backend | 4.067 | — | 0.210 |
| NumPy (broadcast) | — | 108.864 | — | 0.142 |
| Numba (parallel) | — | 3.850 | — | 1.011 |
| Numba (1T) | — | 89.697 | — | 0.325 |
| PyTorch (CPU) | — | 1,172.380 | — | 1.354 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.161 | Not run on this backend | 0.317 | — |
| Parakeet (comprehension) | 0.161 | 3.630 | 0.340 | 0.216 |
| JAX (jit) | 4.338 | — | 0.150 | — |
| Parakeet (par operators) | Not run on this backend | 3.642 | — | 0.206 |
| Parakeet (loop, 1T) | Not run on this backend | 89.942 | — | 0.266 |
| NumPy (vectorized) | — | 723.462 | — | 0.841 |
| Numba (parallel) | — | 6.801 | — | 0.597 |
| Numba (1T) | — | 86.355 | — | 0.278 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.409 | Not run on this backend | 0.595 | — |
| Parakeet (NumPy) | 0.420 | 1.240 | 0.541 | 0.242 |
| Parakeet (comprehension) | 0.419 | 1.254 | 0.565 | 0.250 |
| PyTorch (torch.compile) | 0.423 | — | 1.372 | — |
| JAX (jit) | 0.507 | — | 1.743 | — |
| Parakeet (par operators) | Not run on this backend | 1.325 | — | 0.239 |
| Parakeet (loop, 1T) | Not run on this backend | 21.902 | — | 0.292 |
| NumPy (broadcast) | — | 1,009.396 | — | 1.013 |
| Numba (parallel) | — | 2.408 | — | 0.543 |
| PyTorch (broadcast) | — | 343.366 | — | 0.342 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.948 | 15.934 | 0.586 | 0.410 |
| Parakeet (par.parfor) | 0.562 | Not run on this backend | 0.356 | — |
| Parakeet (comprehension) | 0.884 | 16.678 | 0.377 | 0.336 |
| PyTorch (torch.compile) | 0.304 | — | 5.021 | — |
| JAX (jit) | 2.205 | — | 0.138 | — |
| Parakeet (par operators) | Not run on this backend | 12.758 | — | 0.289 |
| Parakeet (loop, 1T) | Not run on this backend | 58.090 | — | 0.345 |
| NumPy (slicing) | — | 24.610 | — | 0.028 |
| Numba (parallel) | — | 8.014 | — | 0.691 |
| PyTorch (conv2d) | — | 60.707 | — | 0.077 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.547 | Not run on this backend | 0.304 | — |
| JAX (associative_scan) | 0.885 | — | 1.729 | — |
| Parakeet (parallel scan) | Not run on this backend | 14.667 | — | 0.235 |
| Parakeet (SciPy lfilter) | Not run on this backend | 15.413 | — | 0.237 |
| Parakeet (1T) | Not run on this backend | 33.330 | — | 0.220 |
| SciPy (lfilter) | — | 67.345 | — | 0.067 |
| Numba (1T) | — | 26.220 | — | 0.161 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.115 | 13.536 | 1.029 | 0.559 |
| Parakeet (comprehension) | 4.111 | 14.270 | 1.014 | 0.521 |
| PyTorch (torch.compile) | 0.475 | — | 2.406 | — |
| JAX (jit) | 0.906 | — | 0.498 | — |
| Parakeet (loop, 1T) | Not run on this backend | 2,089.352 | — | 2.178 |
| NumPy (matmul + add.at) | — | 131.520 | — | 0.129 |
| Numba (parallel) | — | 10.510 | — | 3.115 |
| PyTorch (cdist + scatter) | — | 225.039 | — | 0.243 |
| scikit-learn (KMeans, 1 iter) | — | 65.239 | — | 0.091 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.43.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.735 | Not run on this backend | 0.397 | — |
| Parakeet (Biotite sequences to score) | 11.425 | 4.445 | 0.571 | 0.498 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.870 | — | 0.338 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.310 | — | 0.478 |
| Parakeet (traceback, 1T) | Not run on this backend | 14.161 | — | 0.417 |
| Biopython (C PairwiseAligner) | — | 17.269 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 21.990 | — | 0.022 |
| parasail (C SIMD) | — | 10.582 | — | 0.010 |
| Numba (parallel) | — | 0.889 | — | 1.234 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.542 | Not run on this backend | 0.470 | — |
| Parakeet (list[str] to result) | 1.321 | 2.028 | 0.475 | 0.272 |
| Parakeet (pandas Arrow strings to result) | 1.064 | 1.631 | 0.281 | 0.277 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.685 | — | 0.601 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.589 | — | 0.189 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.541 | — | 0.214 |
| edlib (C++ Myers) | — | 6.127 | — | 0.005 |
| rapidfuzz (C++ SIMD) | — | 4.595 | — | 0.005 |
| Numba (parallel) | — | 0.656 | — | 2.401 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.280 | Not run on this backend | 1.459 | — |
| PyTorch (torch.compile float32) | 0.629 | — | 3.123 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 15.079 | — | 2.858 |
| Parakeet (tiled, 1T) | Not run on this backend | 18.295 | — | 0.454 |
| Parakeet (naive loop, 1T) | Not run on this backend | 21.265 | — | 0.193 |
| RDKit (C++ BulkTanimoto) | — | 269.275 | — | 0.309 |
| Numba (parallel) | — | 1.268 | — | 1.056 |
| SciPy (cdist jaccard) | — | 8,023.890 | — | 7.870 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.080 | Not run on this backend | 3.925 | — |
| Parakeet (comprehension) | 1.131 | Not run on this backend | 3.660 | — |
| Parakeet (Biotite atoms to result) | 1.480 | Not run on this backend | 3.664 | — |
| PyTorch (batched SVD) | 1.476 | 14.019 | 0.749 | 0.026 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.917 | — | 3.589 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.879 | — | 2.433 |
| Parakeet (naive loop, 1T) | Not run on this backend | 9.220 | — | 2.812 |
| NumPy (batched SVD) | — | 24.401 | — | 0.024 |
| Biotite (batched f32) | — | 20.770 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.539 | — | 2.323 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.344 | Not run on this backend | 0.266 | — |
| PyTorch (scatter_add) | 0.720 | — | 0.042 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 12.074 | — | 0.264 |
| Parakeet (scatter, 1T) | Not run on this backend | 12.069 | — | 0.176 |
| Parakeet (naive loop, 1T) | Not run on this backend | 17.176 | — | 0.172 |
| NumPy (6× bincount) | — | 26.028 | — | 0.029 |
| Numba (1T) | — | 8.480 | — | 0.198 |
| Numba (parallel) | — | 41.744 | — | 2.006 |
| PyTorch (scatter) | — | 20.480 | — | 0.019 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.157 | 1.954 | 0.531 | 0.304 |
| Parakeet (par.parfor) | 0.149 | 0.987 | 0.351 | 0.219 |
| Parakeet (NumPy) | 0.326 | 5.262 | 1.383 | 0.934 |
| Parakeet (Biotite atoms to result) | 1.356 | Not run on this backend | 4.170 | — |
| PyTorch (torch.compile) | 0.071 | — | 1.796 | — |
| JAX (jit) | 0.202 | — | 0.384 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.617 | — | 0.232 |
| NumPy (broadcast) | — | 30.119 | — | 0.033 |
| Biotite (dihedral) | — | 27.236 | — | 0.028 |
| Numba (parallel) | — | 0.779 | — | 0.688 |
| PyTorch (vectorized) | — | 19.909 | — | 0.022 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.651 | — | 3.790 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.972 | Not run on this backend | 0.403 | — |
| Parakeet (filter_pairs) | 1.181 | Not run on this backend | 0.470 | — |
| Parakeet (Biotite atoms to result) | 3.208 | 3.146 | 0.411 | 0.289 |
| PyTorch (cdist + nonzero) | 0.830 | — | 0.034 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.486 | — | 0.712 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.056 | — | 0.272 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.406 | — | 0.267 |
| Parakeet (loop, 1T) | Not run on this backend | 17.335 | — | 0.247 |
| SciPy (cKDTree.query_pairs) | — | 5.335 | — | 0.005 |
| Biotite (CellList) | — | 7.567 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 2.674 | — | 1.016 |
| SciPy (cdist full matrix) | — | 90.599 | — | 0.097 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 91.690 | 145.559 | 0.653 | 0.533 |
| Parakeet (FASTQ text pairs to result) | 141.699 | 109.335 | 0.655 | 0.473 |
| Parakeet (read comprehension) | Not run on this backend | 140.112 | — | 0.603 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 614.855 | — | 0.988 |
| Numba (parallel rolling) | — | 510.586 | — | 3.819 |
| Biotite (KmerAlphabet) | — | 5,872.399 | — | 10.035 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.806 | Not run on this backend | 0.762 | — |
| Parakeet (list[str] to result) | 6.219 | 3.960 | 0.251 | 0.165 |
| Parakeet (packed, multicore) | Not run on this backend | 1.183 | — | 0.473 |
| Parakeet (packed, 1T) | Not run on this backend | 7.537 | — | 0.419 |
| Numba (same unitig scoring, parallel) | — | 0.864 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 356.771 | Not run on this backend | 2.508 | — |
| Parakeet (list[str] to abundance) | 392.810 | 51.080 | 2.503 | 0.666 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.284 | — | 0.603 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 120.514 | — | 0.553 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 85.177 | — | 0.516 |
| Numba (parallel EC + EM) | — | 24.771 | — | 3.772 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 18.341 | 3.404 | 1.835 | 0.973 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.232 | — | 1.926 |
| Parakeet (1T) | Not run on this backend | 29.800 | — | 0.031 |
| Numba (parallel, 32T) | — | 9.129 | — | 14.479 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,756.863 | — | 2.027 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.127 | 1.562 | 0.566 | 0.648 |
| Parakeet (pandas, dense keys) | 1.149 | 2.034 | 0.428 | 0.973 |
| Parakeet (SeriesGroupBy .agg) | 1.216 | 2.205 | 0.291 | 0.539 |
| Parakeet (pandas, dynamic keys) | 1.576 | 13.223 | 0.980 | 1.142 |
| Parakeet (direct pd.DataFrame) | 1.913 | 16.423 | 0.744 | 1.027 |
| pandas (eager) | — | 26.043 | — | 0.036 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.987 | 24.980 | 1.348 | 1.423 |
| Parakeet (direct pd.DataFrame) | 4.030 | 32.175 | 1.237 | 1.532 |
| pandas (eager) | — | 56.102 | — | 0.049 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.485 | 11.507 | 0.679 | 1.332 |
| Parakeet (direct pd.DataFrame) | 9.147 | 16.205 | 0.553 | 0.823 |
| pandas (eager) | — | 9.641 | — | 0.033 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.002 | 2.705 | 0.287 | 0.410 |
| Parakeet (direct pd.DataFrame) | 1.488 | 3.187 | 0.197 | 0.317 |
| pandas (eager) | — | 5.434 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.368 | 2.504 | 0.305 | 0.647 |
| Parakeet (direct pd.Series) | 6.611 | 2.844 | 0.211 | 0.362 |
| pandas (eager) | — | 23.410 | — | 0.042 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.855 | 6.665 | 0.554 | 0.560 |
| Parakeet (direct pd.Series) | 13.084 | 6.794 | 0.397 | 0.471 |
| pandas (eager) | — | 30.273 | — | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.966 | 1.700 | 0.320 | 0.503 |
| Parakeet (direct pd.Series Arrow) | 1.206 | 1.999 | 0.211 | 0.292 |
| pandas (eager, object str) | — | 20.111 | — | 0.024 |
| pandas (eager, pyarrow str) | — | 21.906 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.282 | 11.200 | 0.403 | 0.676 |
| Parakeet (direct pd.Series Float64) | 7.248 | 12.712 | 0.309 | 0.457 |
| pandas (eager) | — | 31.944 | — | 0.037 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.145 | 2.681 | 0.256 | 0.417 |
| Parakeet (direct pd.DataFrame) | 1.375 | 3.248 | 0.190 | 0.362 |
| pandas (eager) | — | 31.261 | — | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.835 | 0.306 | 0.205 | 0.283 |
| Python class + NumPy (eager) | — | 1.577 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.329 | 2.593 | 0.180 | 0.212 |
| Parakeet (Alphabet LUT) | 1.365 | 0.950 | 0.177 | 0.216 |
| Parakeet (loop) | 0.972 | Not run on this backend | 0.179 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.527 | — | 0.235 |
| NumPy (broadcast) | — | 14.448 | — | 0.015 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.716 | 1.622 | 1.395 | 1.464 |
| pandas (eager) | — | 0.586 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.747 | 0.921 | 0.253 | 0.300 |
| pandas (eager) | — | 0.944 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.251 | 1.983 | 0.262 | 0.340 |
| pandas (eager) | — | 4.868 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.974 | 1.568 | 0.294 | 0.749 |
| pandas (eager) | — | 3.567 | — | 0.005 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.519 | 0.530 |
| Parakeet (comprehension) | 0.513 | 0.446 |
| Parakeet (par.* combinators) | 0.558 | 0.454 |
| Parakeet (par.map) | 0.455 | 0.421 |
| Parakeet (for loop) | 0.382 | 0.433 |
| Numba (parallel) | 0.296 | 1.197 |
| Faiss (IndexFlatL2) | 0.487 | 0.003 |
| SciPy (cKDTree) | 9.871 | 0.011 |
| scikit-learn (brute) | 1.249 | 0.025 |
| PyKeOps | 0.519 | 6.858 |
| PyTorch (cdist) | 261.853 | 0.277 |
| NumPy | 9.376 | 0.022 |
| JAX jit (blocked GEMM) | 0.650 | 0.259 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.373 | 0.449 |
| Parakeet (par.nn helpers) | 1.174 | 0.317 |
| Parakeet (comprehension) | 1.143 | 0.341 |
| Parakeet (par.* combinators) | 1.208 | 0.318 |
| Parakeet (for loop) | 2.301 | 0.361 |
| Numba (parallel) | 0.503 | 2.041 |
| PyKeOps | 0.784 | 6.731 |
| SciPy (cdist) | 1.383 | 0.008 |
| PyTorch (cdist) | 238.564 | 0.261 |
| NumPy | 10.466 | 0.012 |
| JAX jit (blocked GEMM) | 1.483 | 0.109 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.518 | 0.002 |
| Parakeet (comprehension) | 1.464 | 0.002 |
| Parakeet (par.* combinators) | 1.392 | 0.002 |
| Parakeet (par.map) | 1.344 | 0.001 |
| Parakeet (for loop) | 1.321 | 0.002 |
| Numba (parallel) | 3.540 | 0.003 |
| Faiss (IndexFlatL2) | 2.051 | 0.003 |
| SciPy (cKDTree) | 14.834 | 0.016 |
| scikit-learn (brute) | 19.944 | 0.024 |
| PyKeOps | 3.099 | 6.361 |
| PyTorch (cdist) | 232.179 | 0.267 |
| NumPy | 258.521 | 0.280 |
| JAX jit (blocked GEMM) | 5.517 | 0.105 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.075 | 0.053 |
| Parakeet (par.nn helpers) | 4.002 | 0.005 |
| Parakeet (comprehension) | 4.122 | 0.004 |
| Parakeet (par.* combinators) | 4.149 | 0.004 |
| Parakeet (for loop) | 9.805 | 0.376 |
| Numba (parallel) | 4.955 | 0.009 |
| PyKeOps | 5.279 | 6.522 |
| SciPy (cdist) | 86.952 | 0.086 |
| PyTorch (cdist) | 263.584 | 0.268 |
| NumPy | 307.777 | 0.322 |
| JAX jit (blocked GEMM) | 12.395 | 0.185 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.286 | 0.457 |
| Parakeet (par.nn helpers) | 1.827 | 0.465 |
| Parakeet (par.* combinators) | 1.976 | 0.594 |
| PyTorch SDPA | 610.427 | 0.604 |
| NumPy | 7.444 | 0.020 |
| JAX jit (causal SDPA) | 3.045 | 0.123 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.133 | 0.334 |
| Parakeet (par.nn helpers) | 1.570 | 0.339 |
| Parakeet (par.* combinators) | 1.580 | 0.419 |
| PyTorch (cross_entropy) | 1.649 | 0.006 |
| NumPy | 3.454 | 0.004 |
| JAX jit (blocked logsumexp) | 3.402 | 0.149 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.564 | 0.318 |
| Parakeet (comprehension) | 0.588 | 0.308 |
| Parakeet (NumPy broadcast) | 0.760 | 0.307 |
| Parakeet (for loop) | 0.839 | 0.322 |
| Numba (parallel) | 0.643 | 3.448 |
| Numba (serial) | 0.273 | 0.363 |
| PyTorch (scatter_add) | 0.537 | 0.001 |
| NumPy | 0.826 | 0.001 |
| JAX jit (segment sum) | 0.796 | 0.117 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.43.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`aad77ac361a3`](https://github.com/iskandr/parakeet/commit/aad77ac361a3f8b902f73d7f089d6d3203ec2f04).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.43.0/benchmarks)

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
| Parakeet (planned) | 0.131 | 0.815 | 0.677 | 0.531 |
| Parakeet (source order) | 0.132 | 0.755 | 0.023 | 0.020 |
| JAX jit (factored) | 0.214 | 0.883 | 0.181 | 0.150 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.086 | 0.490 | 0.467 | 0.239 |
| Parakeet (source order) | 0.811 | 0.684 | 0.379 | 0.240 |
| JAX jit (factored) | 0.211 | 0.207 | 0.181 | 0.115 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.081 | 0.513 | 0.468 | 0.273 |
| Parakeet (source order) | 0.911 | 1.016 | 0.392 | 0.250 |
| JAX jit (factored) | 0.178 | 0.531 | 0.134 | 0.076 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.317 | 1.260 | 0.819 | 0.246 |
| Parakeet (separate projections) | 0.232 | 1.276 | 1.116 | 0.233 |
| JAX jit (factored) | 0.320 | 3.374 | 3.469 | 0.071 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.093 | Not run on this backend | 0.189 | — |
| Parakeet (NVRTC) | 0.086 | Not run on this backend | 0.075 | — |
| JAX jit | 0.203 | 1.005 | 0.076 | 0.022 |
| Parakeet (CPU) | Not run on this backend | 0.267 | — | 0.304 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.239 | 3.513 | 0.589 | 0.692 |
| JAX jit (sorted segment reductions) | 0.445 | 6.516 | 0.305 | 0.509 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.456 | 2.791 | 0.348 | 0.460 |
| JAX jit (rolling hyperplane JVP) | 3.166 | 9.017 | 0.160 | 0.357 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.436 | 2.299 | 0.403 | 0.711 |
| JAX jit (rolling hyperplanes) | 2.758 | 4.799 | 0.183 | 0.385 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.795 | 1.903 | 0.317 | 0.562 |
| Parakeet (Arrow input) | 4.742 | 10.517 | 0.226 | 0.271 |
| pandas Categorical | — | 0.085 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.111 | 2.650 | 0.184 | 0.246 |
| JAX jit (static dictionary) | 0.161 | 0.330 | 0.117 | 0.140 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.137 | 1.264 | 0.267 | 0.553 |
| JAX jit (packed gather) | 0.186 | 1.228 | 0.087 | 0.164 |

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
| Parakeet | 0.251 | 9.999 | 1.665 | 0.613 |
| PyTorch matmul | 0.026 | 85.687 | 0.148 | 0.089 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.246 | 3.479 | 1.113 | 0.636 |
| PyTorch matmul | 0.029 | 8.269 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.226 | 2.339 | 1.467 | 0.537 |
| PyTorch matmul | 0.022 | 88.120 | 0.120 | 0.093 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.240 | 1.164 | 0.969 | 0.573 |
| PyTorch matmul | 0.029 | 9.616 | 0.001 | 0.010 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.140 | 16.662 | 0.003 | 0.642 |
| PyTorch eager | 0.224 | 12.503 | 0.001 | 0.010 |
| torch.compile | 0.239 | 3.984 | 1.103 | 3.020 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.672 | 93.480 | 7.931 | 8.883 |
| PyTorch eager | 3.623 | 125.950 | 0.005 | 0.158 |
| torch.compile | 1.623 | 63.656 | 7.312 | 6.423 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.255 | 1.874 | 2.144 | 0.722 |
| PyTorch eager | 0.046 | 2.172 | 0.107 | 0.037 |
| torch.compile | 0.059 | 1.522 | 3.591 | 7.433 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.399 | 2.771 | 2.604 | 0.887 |
| xarray with CuPy | 0.556 | — | 0.350 | — |
| xarray with NumPy | — | 4.641 | — | 0.013 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.835 | 2.830 | 0.643 | 2.277 |
| xarray with CuPy | 0.769 | — | 0.121 | — |
| xarray with NumPy | — | 11.555 | — | 0.020 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.258 | 2.646 | 0.466 | 0.440 |
| CuPy sparse | 0.570 | — | 9.002 | — |
| SciPy sparse | — | 8.301 | — | 0.016 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.439 | 2.278 | 0.464 | 0.446 |
| CuPy | 1.730 | — | 5.905 | — |
| Parakeet (Arrow batch to result) | 1.751 | 3.290 | 0.003 | 0.003 |
| NumPy | — | 0.769 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.765 | 28.234 | 2.820 | 1.106 |
| CuPy | 0.924 | — | 1.133 | — |
| NumPy | — | 5.214 | — | 0.008 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.846 | 1.049 | 1.549 | 1.131 |
| CuPy | 0.863 | — | 1.874 | — |
| NumPy | — | 11.903 | — | 0.010 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.351 | 1.185 | 0.957 | 0.674 |
| CuPy | 0.494 | — | 1.086 | — |
| NumPy | — | 0.991 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.231 | 1.025 | 1.384 | 0.588 |
| CuPy | 0.309 | — | 0.311 | — |
| NumPy | — | 0.586 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.361 | 2.002 | 0.818 | 0.894 |
| CuPy | 0.851 | — | 0.089 | — |
| NumPy | — | 1.573 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 6.131 | 0.297 | 0.350 |
| CuPy | 0.132 | — | 0.378 | — |
| NumPy | — | 0.531 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.253 | 0.297 | 0.225 | 0.224 |
| RDKit bulk (CPU) | 0.027 | 0.038 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.747 | 10.765 | 0.009 | 0.012 |
| RDKit parse and bulk (CPU) | 5.177 | 7.293 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.43.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.248 | 1.180 | 0.453 | 0.649 |
| JAX ragged_dot | 0.344 | 6.800 | 3.230 | 0.221 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.705 | 0.252 | 0.278 |
| CuPy | 0.438 | — | 0.673 | — |
| NumPy | — | 1.915 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.226 | 0.647 | 0.228 | 0.241 |
| CuPy | 0.273 | — | 0.189 | — |
| NumPy | — | 1.130 | — | 0.002 |

<!-- end measurements -->
