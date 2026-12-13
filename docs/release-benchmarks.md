# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.21 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.21) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.776 | 436.858 | 1.607 | 1.322 |
| Parakeet (comprehension) | 29.997 | 417.496 | 0.426 | 0.797 |
| Parakeet (par.* combinators) | 31.690 | 360.295 | 1.103 | 0.775 |
| Parakeet (par.map) | 30.119 | 425.551 | 0.397 | 0.775 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.669 | — | 0.333 | — |
| torch.compile | 18.042 | — | 9.653 | — |
| torch.compile (broadcast) | 74.686 | — | 7.284 | — |
| JAX jit | 130.349 | — | 0.463 | — |
| JAX jit (blocked GEMM) | 25.941 | 810.678 | 3.091 | 1.129 |
| Faiss (IndexFlatL2) | 18.335 | 1,413.437 | 0.128 | 1.200 |
| PyKeOps | 43.151 | 1,204.401 | 0.279 | 7.432 |
| Numba (parallel) | — | 1,608.019 | — | 2.760 |
| SciPy (cKDTree) | — | 2,554.661 | — | 2.932 |
| scikit-learn (brute) | — | 10,126.940 | — | 10.221 |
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
| Parakeet (NumPy style) · untiled | 7.885 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.699 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.731 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.762 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.423 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.804 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.434 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.830 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.713 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.652 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.241 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.128 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.595 | 2,392.905 | 2.874 | 2.813 |
| Parakeet (par.nn helpers) | 68.805 | 2,387.236 | 0.477 | 2.652 |
| Parakeet (comprehension) | 68.653 | 2,401.159 | 1.450 | 2.690 |
| Parakeet (par.* combinators) | 68.760 | 2,482.140 | 0.459 | 2.657 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.315 | — | 0.100 | — |
| torch.compile | 35.086 | — | 5.251 | — |
| torch.compile (broadcast) | 91.864 | — | 4.280 | — |
| JAX jit | 148.588 | — | 9.863 | — |
| JAX jit (blocked GEMM) | 49.452 | 5,646.437 | 2.118 | 7.004 |
| PyKeOps | 47.008 | 2,386.735 | 0.181 | 8.595 |
| Numba (parallel) | — | 2,422.748 | — | 4.283 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 23.236 | 529.205 | 4.422 | 1.250 |
| Parakeet (par.nn helpers) | 20.461 | 596.295 | 0.392 | 1.233 |
| Parakeet (par.* combinators) | 17.883 | 549.752 | 4.221 | 1.354 |
| CuPy | 122.998 | — | 7.160 | — |
| PyTorch SDPA | 13.967 | 114,809.721 | 0.181 | 117.947 |
| torch.compile | 13.036 | — | 0.201 | — |
| JAX jit | 22.635 | — | 3.734 | — |
| JAX jit (causal SDPA) | 22.701 | 1,964.794 | 0.764 | 1.994 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.822 | 25.601 | 0.615 | 0.316 |
| Parakeet (comprehension) | 13.508 | 27.694 | 0.514 | 0.330 |
| Parakeet (NumPy broadcast) | 13.515 | 27.764 | 0.387 | 0.322 |
| Parakeet (for loop) | 13.538 | 25.275 | 0.440 | 0.316 |
| CuPy | 26.455 | — | 1.309 | — |
| PyTorch (scatter_add) | 26.447 | 75.727 | 0.089 | 0.085 |
| torch.compile | 13.313 | — | 1.421 | — |
| JAX jit | 13.632 | — | 0.220 | — |
| JAX jit (segment sum) | 25.693 | 63.771 | 0.208 | 0.158 |
| Numba (parallel) | — | 14.359 | — | 2.655 |
| Numba (serial) | — | 53.909 | — | 0.422 |
| NumPy | — | 138.334 | — | 0.134 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 126.931 | Not run on this backend | 1.980 | — |
| Parakeet (BFS->DFS, CUDA) | 134.584 | Not run on this backend | 1.746 | — |
| XGBoost (CUDA hist, 1 tree) | 10.574 | — | 0.114 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.534 | — | 1.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 14.210 | — | 1.092 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 26.979 | — | 1.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 13.682 | — | 1.335 |
| scikit-learn (HistGB) | — | 71.490 | — | 0.112 |
| LightGBM (1 tree) | — | 4.403 | — | 0.039 |
| XGBoost (hist, 1 tree) | — | 3.102 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 80.744 | Not run on this backend | 0.084 | — |
| Parakeet (BFS->DFS, CUDA) | 90.385 | Not run on this backend | 0.091 | — |
| XGBoost (CUDA hist, 1 tree) | 9.187 | — | 0.013 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.510 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.426 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.568 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.371 | — | 0.006 |
| scikit-learn (HistGB) | — | 57.958 | — | 0.074 |
| LightGBM (1 tree) | — | 6.748 | — | 0.028 |
| XGBoost (hist, 1 tree) | — | 2.910 | — | 0.140 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.916 | 2,862.657 | 3.274 | 3.146 |
| Parakeet (par.nn helpers) | 38.037 | 3,058.899 | 0.329 | 3.299 |
| Parakeet (par.* combinators) | 37.703 | 3,044.828 | 0.822 | 3.289 |
| CuPy | 75.000 | — | 0.908 | — |
| PyTorch (cross_entropy) | 21.399 | 946.051 | 0.044 | 1.090 |
| torch.compile | 12.551 | — | 2.790 | — |
| JAX jit | 16.535 | — | 5.063 | — |
| JAX jit (blocked logsumexp) | 21.958 | 2,110.164 | 1.087 | 2.621 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.122 | 32.740 | 0.710 | 0.137 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 3.054 | 33.375 | 12.309 | 9.262 | 5.7e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 3.065 | 32.662 | 7.189 | 7.737 | 6e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 3.373 | Not run on this backend | 14.493 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 2.871 | Not run on this backend | 10.008 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 4.847 | 57.138 | 21.938 | 26.951 | 5.7e-08 | 1e-07 | — |
| torch.compile TF32 | 4.791 | — | 7.700 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 5.106 | — | 12.304 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 3.302 | 30.976 | 27.363 | 1.291 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.202 | — | 7.896 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 24.682 | 198.656 | 0.174 | 0.526 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.762 | 399.370 | 12.941 | 15.490 | 1.6e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 15.052 | 346.256 | 9.541 | 14.152 | 1.6e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 7.456 | Not run on this backend | 14.092 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 7.822 | Not run on this backend | 9.981 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.628 | 145.974 | 16.424 | 12.437 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 7.640 | — | 12.548 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 10.729 | — | 13.179 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 13.921 | 234.649 | 42.304 | 1.205 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.731 | — | 10.943 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.086 | 1,111.319 | 0.100 | 1.618 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 59.123 | 1,669.388 | 13.214 | 27.129 | 1.8e-07 | 1.2e-07 | 297 |
| Parakeet par.nn.Module FP32 | 59.465 | 1,411.356 | 12.845 | 26.158 | 1.9e-07 | 1.3e-07 | 270 |
| Parakeet NumPy functional TF32 | 23.866 | Not run on this backend | 15.739 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 28.089 | Not run on this backend | 12.861 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.951 | 856.189 | 21.341 | 17.488 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.112 | — | 17.602 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.267 | — | 17.061 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 49.015 | 1,152.224 | 44.827 | 2.543 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 21.078 | — | 11.935 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.21/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 19.015 | 0.869 |
| Parakeet TF32 PTX | 7.157 | 24.485 |
| Parakeet TF32 NVRTC | 7.066 | 18.242 |
| Parakeet TF32 nvcc | 7.736 | 18.032 |
| torch.compile FP32 | 11.806 | 4.505 |
| torch.compile TF32 | 11.264 | 1.409 |
| torch.compile SDPA TF32 | 10.628 | 1.687 |
| JAX jit FP32 | 12.772 | 43.762 |
| JAX jit TF32 | 7.109 | 12.342 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.181 | 2,113.791 | 0.792 | 3.729 |
| Parakeet (2D comprehension) | 25.289 | 2,056.702 | 0.430 | 2.270 |
| PyTorch (CUDA eager) | 302.131 | — | 0.451 | — |
| PyTorch (CUDA torch.compile) | 16.350 | — | 157.827 | — |
| JAX (CUDA jit) | 28.601 | — | 7.153 | — |
| Numba (parallel) | — | 1,056.882 | — | 1.859 |
| PyTorch (shifted stencil) | — | 16,618.274 | — | 17.584 |
| JAX (jit shifted stencil) | — | 2,289.263 | — | 3.251 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 27.758 | 1,280.941 | 3.854 | 2.202 |
| Parakeet (online parfor, O(N) mem) | 847.408 | 1,881.520 | 1.500 | 2.531 |
| PyTorch (CUDA eager) | 46.785 | — | 0.581 | — |
| PyTorch (CUDA torch.compile) | 16.323 | — | 37.563 | — |
| JAX (CUDA jit) | 12.455 | — | 6.124 | — |
| SciPy (cdist + logsumexp) | — | 22,340.707 | — | 23.415 |
| Numba (parallel online) | — | 1,082.258 | — | 2.946 |
| PyTorch (cdist + logsumexp) | — | 2,708.174 | — | 2.705 |
| JAX (jit + logsumexp) | — | 1,507.021 | — | 1.418 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.934 | 626.480 | 0.377 | 0.808 |
| Parakeet (NumPy vectorized) | 10.339 | 657.082 | 0.741 | 1.077 |
| PyTorch (CUDA eager) | 873.359 | — | 0.875 | — |
| JAX (CUDA jit) | 35.044 | — | 0.233 | — |
| NumPy (vectorized RK4) | — | 27,630.232 | — | 33.662 |
| Numba (parallel) | — | 612.529 | — | 1.171 |
| PyTorch (vectorized RK4) | — | 9,749.486 | — | 9.363 |
| JAX (jit + fori_loop) | — | 4,952.545 | — | 5.177 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.924 | 1,001.157 | 1.691 | 1.435 |
| Parakeet (par.value_and_grad) | 68.733 | 3,147.023 | 1.042 | 3.489 |
| Parakeet (closed-form grad) | 69.090 | 2,501.124 | 0.854 | 3.209 |
| PyTorch (CUDA autograd) | 42.043 | — | 0.204 | — |
| JAX (CUDA jit + value_and_grad) | 31.693 | — | 0.604 | — |
| NumPy (vectorized GD) | — | 2,260.067 | — | 2.188 |
| Numba (parallel) | — | 123.805 | — | 1.586 |
| PyTorch (autograd GD) | — | 8,026.413 | — | 7.049 |
| JAX (jit + value_and_grad) | — | 4,858.749 | — | 4.938 |
| scikit-learn (L-BFGS solver) | — | 488.769 | — | 0.483 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.449 | 21.827 | 0.422 | 0.694 |
| JAX (sorted segment sum) | 6.674 | — | 0.233 | — |
| Parakeet (comprehension) | Not run on this backend | 20.046 | — | 0.291 |
| Parakeet (loop, 1T) | Not run on this backend | 22.923 | — | 0.327 |
| SciPy (scipy.sparse CSR) | — | 54.298 | — | 0.059 |
| Numba (parallel) | — | 17.420 | — | 1.032 |
| PyTorch (sparse CSR mm) | — | 21.176 | — | 0.036 |
| JAX (jit segment_sum) | — | 160.083 | — | 0.407 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.404 | 1.566 | 0.467 | 0.269 |
| JAX (batched anti-diagonals) | 5.577 | — | 0.182 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.977 | — | 0.257 |
| Numba (parallel) | — | 0.896 | — | 1.017 |
| NumPy (anti-diagonal batched) | — | 1,011.512 | — | 1.043 |
| PyTorch (anti-diagonal batched) | — | 165.332 | — | 0.150 |
| JAX (vmap + lax.scan) | — | 60.423 | — | 0.407 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.075 | 2.502 | 0.526 | 0.296 |
| JAX (jit + lax.scan) | 3.692 | 34.372 | 0.180 | 0.249 |
| NumPy (batched vectorized) | — | 380.633 | — | 0.377 |
| Numba (parallel) | — | 1.615 | — | 1.609 |
| PyTorch (batched vectorized) | — | 56.034 | — | 0.074 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.674 | 3.967 | 0.682 | 2.126 |
| Parakeet (par.map) | 0.668 | Not run on this backend | 0.364 | — |
| Parakeet (comprehension) | 0.654 | 4.234 | 0.336 | 0.197 |
| PyTorch (torch.compile) | 0.159 | — | 5.265 | — |
| PyTorch (eager) | 0.671 | — | 0.092 | — |
| JAX (jit) | 0.400 | — | 0.267 | — |
| Parakeet (par operators) | Not run on this backend | 5.017 | — | 0.236 |
| Parakeet (loop, 1T) | Not run on this backend | 4.029 | — | 0.212 |
| NumPy (broadcast) | — | 113.914 | — | 0.161 |
| Numba (parallel) | — | 2.312 | — | 1.133 |
| Numba (1T) | — | 88.335 | — | 0.344 |
| PyTorch (CPU) | — | 1,332.431 | — | 1.546 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.208 | Not run on this backend | 0.330 | — |
| Parakeet (comprehension) | 0.202 | 3.578 | 0.338 | 0.201 |
| JAX (jit) | 4.287 | — | 0.154 | — |
| Parakeet (par operators) | Not run on this backend | 3.630 | — | 0.202 |
| Parakeet (loop, 1T) | Not run on this backend | 90.147 | — | 0.256 |
| NumPy (vectorized) | — | 1,105.235 | — | 0.756 |
| Numba (parallel) | — | 6.359 | — | 0.634 |
| Numba (1T) | — | 85.603 | — | 0.303 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.426 | Not run on this backend | 0.631 | — |
| Parakeet (NumPy) | 0.433 | 1.062 | 0.595 | 0.232 |
| Parakeet (comprehension) | 0.439 | 1.135 | 0.622 | 0.244 |
| PyTorch (torch.compile) | 0.508 | — | 1.645 | — |
| JAX (jit) | 0.570 | — | 2.413 | — |
| Parakeet (par operators) | Not run on this backend | 1.181 | — | 0.235 |
| Parakeet (loop, 1T) | Not run on this backend | 19.130 | — | 0.325 |
| NumPy (broadcast) | — | 976.507 | — | 0.994 |
| Numba (parallel) | — | 1.830 | — | 0.524 |
| PyTorch (broadcast) | — | 346.249 | — | 0.351 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.538 | 9.680 | 0.493 | 0.389 |
| Parakeet (par.parfor) | 0.580 | Not run on this backend | 0.396 | — |
| Parakeet (comprehension) | 0.781 | 15.276 | 0.565 | 0.369 |
| PyTorch (torch.compile) | 0.315 | — | 6.386 | — |
| JAX (jit) | 2.207 | — | 0.129 | — |
| Parakeet (par operators) | Not run on this backend | 11.444 | — | 0.312 |
| Parakeet (loop, 1T) | Not run on this backend | 18.611 | — | 0.319 |
| NumPy (slicing) | — | 24.523 | — | 0.027 |
| Numba (parallel) | — | 1.903 | — | 0.556 |
| PyTorch (conv2d) | — | 40.589 | — | 0.105 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.671 | Not run on this backend | 0.576 | — |
| JAX (associative_scan) | 0.905 | — | 2.123 | — |
| Parakeet (parallel scan) | Not run on this backend | 13.805 | — | 0.261 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.148 | — | 0.415 |
| Parakeet (1T) | Not run on this backend | 29.352 | — | 0.201 |
| SciPy (lfilter) | — | 62.456 | — | 0.063 |
| Numba (1T) | — | 22.595 | — | 0.146 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.587 | 12.576 | 1.155 | 0.504 |
| Parakeet (comprehension) | 1.655 | 12.839 | 0.971 | 0.509 |
| PyTorch (torch.compile) | 0.581 | — | 2.868 | — |
| JAX (jit) | 0.913 | — | 0.615 | — |
| Parakeet (loop, 1T) | Not run on this backend | 84.726 | — | 0.396 |
| NumPy (matmul + add.at) | — | 126.037 | — | 0.130 |
| Numba (parallel) | — | 9.079 | — | 3.139 |
| PyTorch (cdist + scatter) | — | 282.687 | — | 0.260 |
| scikit-learn (KMeans, 1 iter) | — | 50.075 | — | 0.092 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.21/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.366 | Not run on this backend | 0.717 | — |
| Parakeet (Biotite sequences to score) | 17.416 | 3.972 | 1.016 | 0.543 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.911 | — | 0.347 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.427 | — | 0.538 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.720 | — | 0.597 |
| Biopython (C PairwiseAligner) | — | 15.352 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.253 | — | 0.026 |
| parasail (C SIMD) | — | 12.756 | — | 0.013 |
| Numba (parallel) | — | 0.428 | — | 1.293 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.088 | Not run on this backend | 1.093 | — |
| Parakeet (list[str] to result) | 6.164 | 1.907 | 0.841 | 0.340 |
| Parakeet (pandas Arrow strings to result) | 5.732 | 1.257 | 0.481 | 0.340 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.665 | — | 0.718 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.843 | — | 0.278 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.287 | — | 0.246 |
| edlib (C++ Myers) | — | 7.157 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.968 | — | 0.005 |
| Numba (parallel) | — | 0.139 | — | 2.381 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.366 | Not run on this backend | 2.600 | — |
| PyTorch (torch.compile float32) | 0.811 | — | 4.958 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 22.750 | — | 2.153 |
| Parakeet (tiled, 1T) | Not run on this backend | 54.471 | — | 0.455 |
| Parakeet (naive loop, 1T) | Not run on this backend | 60.239 | — | 0.231 |
| RDKit (C++ BulkTanimoto) | — | 364.553 | — | 0.357 |
| Numba (parallel) | — | 4.405 | — | 0.782 |
| SciPy (cdist jaccard) | — | 7,770.402 | — | 7.690 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.345 | Not run on this backend | 6.521 | — |
| Parakeet (comprehension) | 1.063 | Not run on this backend | 6.682 | — |
| Parakeet (Biotite atoms to result) | 2.304 | Not run on this backend | 6.527 | — |
| PyTorch (batched SVD) | 2.146 | 7.511 | 1.103 | 0.059 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.040 | — | 3.271 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.922 | — | 2.854 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.912 | — | 2.460 |
| NumPy (batched SVD) | — | 29.617 | — | 0.030 |
| Biotite (batched f32) | — | 29.880 | — | 0.032 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.119 | — | 3.103 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.477 | Not run on this backend | 0.372 | — |
| PyTorch (scatter_add) | 0.966 | — | 0.039 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.288 | — | 0.347 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.810 | — | 0.248 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.426 | — | 0.227 |
| NumPy (6× bincount) | — | 35.905 | — | 0.042 |
| Numba (1T) | — | 8.128 | — | 0.266 |
| Numba (parallel) | — | 92.775 | — | 3.371 |
| PyTorch (scatter) | — | 31.043 | — | 0.028 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.278 | 1.865 | 0.839 | 0.410 |
| Parakeet (par.parfor) | 0.267 | 1.210 | 0.499 | 0.301 |
| Parakeet (NumPy) | 0.412 | 5.697 | 1.941 | 1.535 |
| Parakeet (Biotite atoms to result) | 2.561 | Not run on this backend | 6.764 | — |
| PyTorch (torch.compile) | 0.132 | — | 2.514 | — |
| JAX (jit) | 0.380 | — | 0.570 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.398 | — | 0.279 |
| NumPy (broadcast) | — | 35.949 | — | 0.044 |
| Biotite (dihedral) | — | 44.106 | — | 0.042 |
| Numba (parallel) | — | 0.383 | — | 0.958 |
| PyTorch (vectorized) | — | 10.682 | — | 0.015 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.747 | — | 4.192 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 4.213 | Not run on this backend | 0.610 | — |
| Parakeet (filter_pairs) | 3.945 | Not run on this backend | 0.695 | — |
| Parakeet (Biotite atoms to result) | 6.744 | 3.862 | 0.536 | 0.322 |
| PyTorch (cdist + nonzero) | 0.966 | — | 0.090 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.445 | — | 0.893 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.809 | — | 0.283 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.065 | — | 0.275 |
| Parakeet (loop, 1T) | Not run on this backend | 18.361 | — | 0.277 |
| SciPy (cKDTree.query_pairs) | — | 5.981 | — | 0.008 |
| Biotite (CellList) | — | 7.994 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 1.514 | — | 1.323 |
| SciPy (cdist full matrix) | — | 109.420 | — | 0.112 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 140.227 | 165.984 | 0.946 | 0.613 |
| Parakeet (FASTQ text pairs to result) | 243.210 | 197.572 | 0.978 | 0.603 |
| Parakeet (read comprehension) | Not run on this backend | 179.693 | — | 0.739 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 587.601 | — | 0.984 |
| Numba (parallel rolling) | — | 539.551 | — | 4.394 |
| Biotite (KmerAlphabet) | — | 5,684.007 | — | 11.177 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.064 | Not run on this backend | 1.247 | — |
| Parakeet (list[str] to result) | 9.013 | 3.400 | 0.372 | 0.213 |
| Parakeet (packed, multicore) | Not run on this backend | 1.040 | — | 0.701 |
| Parakeet (packed, 1T) | Not run on this backend | 9.702 | — | 0.567 |
| Numba (same unitig scoring, parallel) | — | 0.339 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 20.753 | Not run on this backend | 1.285 | — |
| Parakeet (list[str] to abundance) | 83.508 | 57.268 | 1.878 | 0.918 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 10.380 | — | 0.780 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 144.049 | — | 0.787 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 77.726 | — | 0.685 |
| Numba (parallel EC + EM) | — | 12.262 | — | 5.040 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 25.434 | 4.398 | 2.963 | 1.149 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.401 | — | 1.949 |
| Parakeet (1T) | Not run on this backend | 24.915 | — | 0.030 |
| Numba (parallel, 32T) | — | 13.166 | — | 13.218 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,162.997 | — | 2.212 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.731 | 1.663 | 1.037 | 0.743 |
| Parakeet (pandas, dense keys) | 2.737 | 2.152 | 0.628 | 1.056 |
| Parakeet (SeriesGroupBy .agg) | 2.800 | 2.020 | 0.426 | 0.565 |
| Parakeet (pandas, dynamic keys) | 13.385 | 3.310 | 1.219 | 1.119 |
| Parakeet (direct pd.DataFrame) | 15.093 | 20.557 | 0.882 | 1.232 |
| pandas (eager) | — | 27.662 | — | 0.039 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 69.504 | 85.066 | 1.468 | 1.587 |
| Parakeet (direct pd.DataFrame) | 73.738 | 82.538 | 1.305 | 1.524 |
| pandas (eager) | — | 46.061 | — | 0.045 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 26.683 | 24.119 | 0.986 | 1.272 |
| Parakeet (direct pd.DataFrame) | 30.177 | 27.785 | 0.904 | 0.882 |
| pandas (eager) | — | 8.854 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.654 | 1.854 | 0.486 | 0.405 |
| Parakeet (direct pd.DataFrame) | 3.590 | 3.025 | 0.312 | 0.323 |
| pandas (eager) | — | 5.249 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.351 | 2.235 | 0.784 | 0.936 |
| Parakeet (direct pd.Series) | 11.252 | 2.729 | 0.583 | 0.671 |
| pandas (eager) | — | 21.612 | — | 0.037 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 18.011 | 6.036 | 0.784 | 0.593 |
| Parakeet (direct pd.Series) | 18.887 | 6.357 | 0.553 | 0.379 |
| pandas (eager) | — | 46.695 | — | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.345 | 1.959 | 0.507 | 0.494 |
| Parakeet (direct pd.Series Arrow) | 2.706 | 2.418 | 0.333 | 0.315 |
| pandas (eager, object str) | — | 19.149 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 19.683 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.378 | 10.814 | 0.625 | 0.718 |
| Parakeet (direct pd.Series Float64) | 14.412 | 13.236 | 0.445 | 0.404 |
| pandas (eager) | — | 28.652 | — | 0.033 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.554 | 2.788 | 0.373 | 0.361 |
| Parakeet (direct pd.DataFrame) | 3.192 | 3.458 | 0.274 | 0.329 |
| pandas (eager) | — | 24.995 | — | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.798 | 0.360 | 0.285 | 0.243 |
| Python class + NumPy (eager) | — | 1.520 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.101 | 2.276 | 0.260 | 0.191 |
| Parakeet (Alphabet LUT) | 2.313 | 0.981 | 0.247 | 0.190 |
| Parakeet (loop) | 2.620 | Not run on this backend | 0.254 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.524 | — | 0.232 |
| NumPy (broadcast) | — | 14.897 | — | 0.016 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 22.399 | 1.835 | 1.515 | 1.423 |
| pandas (eager) | — | 0.478 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.077 | 1.000 | 0.341 | 0.272 |
| pandas (eager) | — | 1.049 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.298 | 1.877 | 0.372 | 0.324 |
| pandas (eager) | — | 4.609 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.640 | 1.944 | 0.429 | 0.441 |
| pandas (eager) | — | 5.796 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.384 | 0.824 |
| Parakeet (comprehension) | 0.429 | 0.395 |
| Parakeet (par.* combinators) | 0.375 | 0.398 |
| Parakeet (par.map) | 0.394 | 0.386 |
| Parakeet (for loop) | 0.348 | 0.402 |
| Numba (parallel) | 0.047 | 1.146 |
| Faiss (IndexFlatL2) | 0.068 | 0.004 |
| SciPy (cKDTree) | 7.762 | 0.009 |
| scikit-learn (brute) | 1.304 | 0.036 |
| PyKeOps | 0.092 | 6.603 |
| PyTorch (cdist) | 236.790 | 0.300 |
| NumPy | 9.463 | 0.013 |
| JAX jit (blocked GEMM) | 0.597 | 0.219 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.068 | 0.430 |
| Parakeet (par.nn helpers) | 1.134 | 0.287 |
| Parakeet (comprehension) | 1.062 | 0.339 |
| Parakeet (par.* combinators) | 1.122 | 0.300 |
| Parakeet (for loop) | 0.877 | 0.291 |
| Numba (parallel) | 0.120 | 1.851 |
| PyKeOps | 0.204 | 6.425 |
| SciPy (cdist) | 1.512 | 0.011 |
| PyTorch (cdist) | 237.766 | 0.224 |
| NumPy | 10.180 | 0.011 |
| JAX jit (blocked GEMM) | 1.103 | 0.093 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.429 | 0.003 |
| Parakeet (comprehension) | 1.330 | 0.002 |
| Parakeet (par.* combinators) | 1.212 | 0.002 |
| Parakeet (par.map) | 1.360 | 0.002 |
| Parakeet (for loop) | 1.201 | 0.002 |
| Numba (parallel) | 2.925 | 0.003 |
| Faiss (IndexFlatL2) | 0.997 | 0.010 |
| SciPy (cKDTree) | 13.058 | 0.017 |
| scikit-learn (brute) | 18.685 | 0.019 |
| PyKeOps | 2.181 | 0.005 |
| PyTorch (cdist) | 226.305 | 0.219 |
| NumPy | 257.020 | 0.291 |
| JAX jit (blocked GEMM) | 5.039 | 0.094 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.435 | 0.007 |
| Parakeet (par.nn helpers) | 5.219 | 0.006 |
| Parakeet (comprehension) | 5.071 | 0.006 |
| Parakeet (par.* combinators) | 4.970 | 0.006 |
| Parakeet (for loop) | 4.556 | 0.006 |
| Numba (parallel) | 4.360 | 0.005 |
| PyKeOps | 4.504 | 0.006 |
| SciPy (cdist) | 83.108 | 0.082 |
| PyTorch (cdist) | 249.257 | 0.301 |
| NumPy | 296.818 | 0.300 |
| JAX jit (blocked GEMM) | 11.197 | 0.124 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.397 | 0.748 |
| Parakeet (par.nn helpers) | 1.449 | 0.724 |
| Parakeet (par.* combinators) | 1.295 | 0.853 |
| PyTorch SDPA | 672.684 | 1.558 |
| NumPy | 7.631 | 0.027 |
| JAX jit (causal SDPA) | 3.133 | 0.178 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.574 | 0.363 |
| Parakeet (par.nn helpers) | 1.780 | 0.375 |
| Parakeet (par.* combinators) | 1.621 | 0.442 |
| PyTorch (cross_entropy) | 16.064 | 0.013 |
| NumPy | 3.688 | 0.006 |
| JAX jit (blocked logsumexp) | 3.764 | 0.179 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.493 | 0.327 |
| Parakeet (comprehension) | 0.495 | 0.323 |
| Parakeet (NumPy broadcast) | 0.523 | 0.316 |
| Parakeet (for loop) | 0.490 | 0.327 |
| Numba (parallel) | 0.107 | 2.832 |
| Numba (serial) | 0.273 | 0.372 |
| PyTorch (scatter_add) | 0.475 | 0.003 |
| NumPy | 0.721 | 0.001 |
| JAX jit (segment sum) | 0.811 | 0.111 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.21 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`a9622c720857`](https://github.com/iskandr/parakeet/commit/a9622c7208571ef96609a4fb5d365eeab0c2b9be).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.21/benchmarks)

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
| Parakeet (planned) | 0.191 | 0.663 | 1.024 | 0.708 |
| Parakeet (source order) | 0.192 | 0.599 | 0.414 | 0.199 |
| JAX jit (factored) | 0.329 | 0.966 | 0.360 | 0.116 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.135 | 0.527 | 0.707 | 0.211 |
| Parakeet (source order) | 0.876 | 0.393 | 0.550 | 0.195 |
| JAX jit (factored) | 0.325 | 0.240 | 0.246 | 0.085 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.154 | 0.459 | 0.705 | 0.220 |
| Parakeet (source order) | 0.954 | 0.773 | 0.585 | 0.201 |
| JAX jit (factored) | 0.282 | 0.524 | 0.208 | 0.067 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.257 | 1.168 | 1.473 | 0.218 |
| Parakeet (separate projections) | 0.253 | 1.175 | 1.983 | 0.214 |
| JAX jit (factored) | 0.491 | 5.119 | 5.946 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.136 | Not run on this backend | 0.423 | — |
| Parakeet (NVRTC) | 0.141 | Not run on this backend | 0.119 | — |
| JAX jit | 0.355 | 0.817 | 0.118 | 0.019 |
| Parakeet (CPU) | Not run on this backend | 0.401 | — | 0.364 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.452 | 3.406 | 1.097 | 0.872 |
| JAX jit (sorted segment reductions) | 0.572 | 5.339 | 0.541 | 0.465 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.543 | 1.972 | 0.480 | 0.323 |
| JAX jit (rolling hyperplane JVP) | 3.281 | 7.400 | 0.228 | 0.311 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.644 | 1.583 | 0.830 | 0.706 |
| JAX jit (rolling hyperplanes) | 4.349 | 4.629 | 0.333 | 0.348 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.405 | 1.433 | 0.650 | 0.621 |
| Parakeet (Arrow input) | 5.934 | 9.221 | 0.398 | 0.224 |
| pandas Categorical | — | 0.071 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.143 | 2.157 | 0.281 | 0.182 |
| JAX jit (static dictionary) | 0.374 | 0.359 | 0.116 | 0.114 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.243 | 0.807 | 0.584 | 0.606 |
| JAX jit (packed gather) | 0.307 | 0.934 | 0.142 | 0.125 |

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
| Parakeet | 0.590 | 2.997 | 3.009 | 0.339 |
| PyTorch matmul | 0.054 | 76.546 | 0.282 | 0.074 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.586 | 2.903 | 2.035 | 0.279 |
| PyTorch matmul | 0.098 | 7.758 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.600 | 0.929 | 2.788 | 0.272 |
| PyTorch matmul | 0.040 | 76.398 | 0.205 | 0.074 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.596 | 1.371 | 1.806 | 0.275 |
| PyTorch matmul | 0.103 | 9.107 | 0.001 | 0.010 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.537 | 2.844 | 0.006 | 0.474 |
| PyTorch eager | 0.680 | 12.116 | 0.002 | 0.005 |
| torch.compile | 0.670 | 0.516 | 1.983 | 2.386 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.698 | 186.011 | 9.249 | 11.288 |
| PyTorch eager | 7.744 | 61.929 | 0.017 | 0.218 |
| torch.compile | 3.380 | 14.686 | 6.229 | 5.432 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.614 | 1.693 | 4.143 | 0.977 |
| PyTorch eager | 0.086 | 23.960 | 0.233 | 0.114 |
| torch.compile | 0.184 | 0.272 | 6.951 | 6.146 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.635 | 2.635 | 4.062 | 0.858 |
| xarray with CuPy | 0.789 | — | 0.383 | — |
| xarray with NumPy | — | 4.182 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 5.765 | 2.241 | 0.843 | 1.929 |
| xarray with CuPy | 1.122 | — | 0.184 | — |
| xarray with NumPy | — | 10.073 | — | 0.017 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.322 | 2.892 | 0.567 | 0.359 |
| CuPy sparse | 0.830 | — | 12.982 | — |
| SciPy sparse | — | 7.403 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.463 | 1.640 | 0.612 | 0.386 |
| CuPy | 2.261 | — | 8.407 | — |
| Parakeet (Arrow batch to result) | 2.454 | 2.841 | 0.006 | 0.002 |
| NumPy | — | 0.541 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 16.598 | 16.265 | 4.502 | 1.040 |
| CuPy | 1.283 | — | 1.655 | — |
| NumPy | — | 3.820 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.380 | 0.690 | 2.329 | 1.154 |
| CuPy | 1.169 | — | 2.546 | — |
| NumPy | — | 10.943 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.581 | 0.956 | 0.783 | 0.623 |
| CuPy | 0.658 | — | 1.531 | — |
| NumPy | — | 0.778 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.295 | 0.766 | 2.272 | 0.494 |
| CuPy | 0.409 | — | 0.401 | — |
| NumPy | — | 0.511 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.569 | 1.614 | 1.053 | 0.846 |
| CuPy | 1.127 | — | 0.136 | — |
| NumPy | — | 1.327 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.281 | 0.564 | 1.228 | 0.298 |
| CuPy | 0.162 | — | 0.379 | — |
| NumPy | — | 0.452 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.423 | 0.318 | 0.291 | 0.195 |
| RDKit bulk (CPU) | 0.039 | 0.029 | 0.001 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 13.166 | 9.144 | 0.017 | 0.011 |
| RDKit parse and bulk (CPU) | 7.516 | 5.677 | 0.008 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.21/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.306 | 0.926 | 0.777 | 0.699 |
| JAX ragged_dot | 0.371 | 5.537 | 4.269 | 0.199 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.260 | 0.449 | 0.314 | 0.227 |
| CuPy | 0.563 | — | 0.920 | — |
| NumPy | — | 1.608 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.239 | 0.215 | 0.285 | 0.182 |
| CuPy | 0.366 | — | 0.264 | — |
| NumPy | — | 0.984 | — | 0.001 |

<!-- end measurements -->
