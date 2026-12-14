# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.26 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.26) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.822 | 402.449 | 1.484 | 1.325 |
| Parakeet (comprehension) | 29.554 | 405.332 | 0.357 | 0.872 |
| Parakeet (par.* combinators) | 31.656 | 353.530 | 0.967 | 0.728 |
| Parakeet (par.map) | 29.620 | 413.231 | 0.355 | 0.848 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.645 | — | 0.306 | — |
| torch.compile | 17.384 | — | 7.805 | — |
| torch.compile (broadcast) | 73.789 | — | 7.290 | — |
| JAX jit | 131.102 | — | 0.463 | — |
| JAX jit (blocked GEMM) | 25.237 | 655.583 | 3.473 | 0.829 |
| Faiss (IndexFlatL2) | 17.746 | 556.668 | 0.117 | 0.611 |
| PyKeOps | 42.822 | 1,198.894 | 0.190 | 7.429 |
| Numba (parallel) | — | 1,547.026 | — | 2.758 |
| SciPy (cKDTree) | — | 8,513.578 | — | 5.827 |
| scikit-learn (brute) | — | 9,619.216 | — | 9.128 |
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
| Parakeet (NumPy style) · untiled | 8.967 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.492 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.062 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.534 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.230 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.538 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.242 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.588 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.974 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.851 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.513 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.746 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.476 | 2,275.075 | 2.302 | 2.661 |
| Parakeet (par.nn helpers) | 68.836 | 2,291.905 | 0.422 | 2.551 |
| Parakeet (comprehension) | 68.967 | 2,286.393 | 1.229 | 2.672 |
| Parakeet (par.* combinators) | 68.595 | 2,287.606 | 0.426 | 2.529 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.756 | — | 0.094 | — |
| torch.compile | 34.444 | — | 4.561 | — |
| torch.compile (broadcast) | 91.082 | — | 3.939 | — |
| JAX jit | 148.948 | — | 6.669 | — |
| JAX jit (blocked GEMM) | 49.418 | 4,169.244 | 1.683 | 5.022 |
| PyKeOps | 46.644 | 2,244.683 | 0.160 | 7.820 |
| Numba (parallel) | — | 2,267.161 | — | 3.761 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.225 | 452.062 | 3.347 | 1.121 |
| Parakeet (par.nn helpers) | 20.345 | 448.564 | 0.323 | 1.101 |
| Parakeet (par.* combinators) | 15.047 | 455.613 | 3.402 | 1.171 |
| CuPy | 123.364 | — | 6.596 | — |
| PyTorch SDPA | 12.637 | 92,912.486 | 0.081 | 89.921 |
| torch.compile | 12.670 | — | 0.144 | — |
| JAX jit | 22.479 | — | 3.724 | — |
| JAX jit (causal SDPA) | 22.496 | 1,779.541 | 0.653 | 1.896 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.696 | 13.150 | 0.512 | 0.285 |
| Parakeet (comprehension) | 13.383 | 17.128 | 0.437 | 0.287 |
| Parakeet (NumPy broadcast) | 13.385 | 17.328 | 0.337 | 0.286 |
| Parakeet (for loop) | 13.389 | 16.847 | 0.381 | 0.282 |
| CuPy | 26.427 | — | 1.170 | — |
| PyTorch (scatter_add) | 26.338 | 72.368 | 0.084 | 0.075 |
| torch.compile | 13.238 | — | 1.256 | — |
| JAX jit | 16.332 | — | 0.205 | — |
| JAX jit (segment sum) | 25.427 | 54.155 | 0.176 | 0.137 |
| Numba (parallel) | — | 9.046 | — | 2.118 |
| Numba (serial) | — | 42.628 | — | 0.365 |
| NumPy | — | 129.579 | — | 0.133 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 115.850 | Not run on this backend | 1.878 | — |
| Parakeet (BFS->DFS, CUDA) | 123.394 | Not run on this backend | 1.474 | — |
| XGBoost (CUDA hist, 1 tree) | 9.156 | — | 0.098 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 21.257 | — | 0.797 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.613 | — | 0.924 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 20.528 | — | 0.779 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 10.506 | — | 1.056 |
| scikit-learn (HistGB) | — | 58.110 | — | 0.085 |
| LightGBM (1 tree) | — | 3.727 | — | 0.036 |
| XGBoost (hist, 1 tree) | — | 2.817 | — | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 74.760 | Not run on this backend | 0.080 | — |
| Parakeet (BFS->DFS, CUDA) | 82.210 | Not run on this backend | 0.086 | — |
| XGBoost (CUDA hist, 1 tree) | 8.202 | — | 0.014 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.542 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.459 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.347 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.290 | — | 0.005 |
| scikit-learn (HistGB) | — | 53.632 | — | 0.057 |
| LightGBM (1 tree) | — | 5.780 | — | 0.025 |
| XGBoost (hist, 1 tree) | — | 2.615 | — | 0.017 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.637 | 1,876.628 | 2.607 | 2.062 |
| Parakeet (par.nn helpers) | 37.601 | 1,887.308 | 0.291 | 2.109 |
| Parakeet (par.* combinators) | 37.388 | 1,950.342 | 0.682 | 2.180 |
| CuPy | 74.912 | — | 0.735 | — |
| PyTorch (cross_entropy) | 19.635 | 702.158 | 0.022 | 0.761 |
| torch.compile | 12.293 | — | 2.457 | — |
| JAX jit | 16.285 | — | 4.854 | — |
| JAX jit (blocked logsumexp) | 21.802 | 1,686.494 | 0.927 | 1.852 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.371 | 23.489 | 0.636 | 0.152 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.340 | 34.549 | 9.411 | 7.692 | 4.9e-08 | 1e-07 | 125 |
| Parakeet par.nn.Module FP32 | 2.390 | 35.401 | 5.934 | 6.975 | 4.4e-08 | 1.1e-07 | 102 |
| Parakeet NumPy functional TF32 | 2.426 | Not run on this backend | 11.468 | — | 7.5e-05 | — | 115 |
| Parakeet par.nn.Module TF32 | 2.300 | Not run on this backend | 8.158 | — | 7.5e-05 | — | 104 |
| torch.compile FP32 | 3.658 | 54.035 | 16.128 | 21.055 | 5.6e-08 | 1e-07 | — |
| torch.compile TF32 | 4.104 | — | 6.655 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 3.812 | — | 11.006 | — | 7e-05 | — | — |
| JAX jit FP32 | 3.083 | 27.892 | 20.714 | 1.071 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.582 | — | 6.825 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.896 | 148.942 | 0.041 | 0.326 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 15.240 | 318.591 | 10.986 | 13.933 | 1.6e-07 | 2.1e-07 | 198 |
| Parakeet par.nn.Module FP32 | 14.351 | 245.730 | 8.031 | 12.596 | 1.5e-07 | 2.1e-07 | 179 |
| Parakeet NumPy functional TF32 | 6.567 | Not run on this backend | 11.217 | — | 7.9e-05 | — | 210 |
| Parakeet par.nn.Module TF32 | 7.953 | Not run on this backend | 8.221 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.419 | 175.036 | 12.891 | 10.291 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.187 | — | 9.767 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 6.428 | — | 10.272 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.070 | 221.689 | 31.899 | 1.110 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.241 | — | 8.556 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.887 | 808.611 | 0.148 | 1.430 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 57.953 | 1,269.176 | 11.437 | 23.930 | 1.8e-07 | 1.2e-07 | 299 |
| Parakeet par.nn.Module FP32 | 55.723 | 1,145.684 | 11.254 | 22.508 | 1.8e-07 | 1.3e-07 | 272 |
| Parakeet NumPy functional TF32 | 23.294 | Not run on this backend | 11.426 | — | 8.1e-05 (4 outlier leaves) | — | 293 |
| Parakeet par.nn.Module TF32 | 23.231 | Not run on this backend | 10.615 | — | 8.2e-05 (5 outlier leaves) | — | 266 |
| torch.compile FP32 | 44.428 | 694.940 | 16.895 | 13.963 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.211 | — | 13.662 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.564 | — | 11.943 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.885 | 947.308 | 32.668 | 2.149 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.128 | — | 9.522 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.26/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.391 | 0.645 |
| Parakeet TF32 PTX | 9.460 | 20.019 |
| Parakeet TF32 NVRTC | 6.608 | 15.903 |
| Parakeet TF32 nvcc | 6.607 | 15.734 |
| torch.compile FP32 | 10.187 | 2.198 |
| torch.compile TF32 | 6.067 | 0.828 |
| torch.compile SDPA TF32 | 6.005 | 0.775 |
| JAX jit FP32 | 12.853 | 35.834 |
| JAX jit TF32 | 9.045 | 10.568 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.305 | 2,014.785 | 0.942 | 3.206 |
| Parakeet (2D comprehension) | 24.402 | 1,945.218 | 0.378 | 2.155 |
| PyTorch (CUDA eager) | 301.770 | — | 0.368 | — |
| PyTorch (CUDA torch.compile) | 16.288 | — | 99.994 | — |
| JAX (CUDA jit) | 27.319 | — | 6.119 | — |
| Numba (parallel) | — | 986.131 | — | 1.733 |
| PyTorch (shifted stencil) | — | 15,329.985 | — | 13.968 |
| JAX (jit shifted stencil) | — | 1,906.695 | — | 2.788 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.426 | 1,206.738 | 2.673 | 1.946 |
| Parakeet (online parfor, O(N) mem) | 849.764 | 1,693.053 | 1.403 | 2.331 |
| PyTorch (CUDA eager) | 46.644 | — | 0.289 | — |
| PyTorch (CUDA torch.compile) | 16.140 | — | 30.564 | — |
| JAX (CUDA jit) | 12.382 | — | 3.853 | — |
| SciPy (cdist + logsumexp) | — | 19,530.535 | — | 19.531 |
| Numba (parallel online) | — | 975.291 | — | 2.878 |
| PyTorch (cdist + logsumexp) | — | 2,803.244 | — | 2.961 |
| JAX (jit + logsumexp) | — | 1,352.985 | — | 1.469 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.011 | 595.306 | 0.560 | 0.753 |
| Parakeet (NumPy vectorized) | 12.593 | 618.766 | 0.645 | 1.010 |
| PyTorch (CUDA eager) | 873.652 | — | 0.882 | — |
| JAX (CUDA jit) | 34.815 | — | 0.244 | — |
| NumPy (vectorized RK4) | — | 32,482.893 | — | 32.711 |
| Numba (parallel) | — | 580.539 | — | 1.318 |
| PyTorch (vectorized RK4) | — | 8,809.962 | — | 7.926 |
| JAX (jit + fori_loop) | — | 5,107.060 | — | 5.260 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 814.188 | 814.848 | 1.526 | 1.184 |
| Parakeet (par.value_and_grad) | 67.639 | 1,768.450 | 0.885 | 1.962 |
| Parakeet (closed-form grad) | 67.626 | 1,817.083 | 0.767 | 2.089 |
| PyTorch (CUDA autograd) | 35.242 | — | 0.174 | — |
| JAX (CUDA jit + value_and_grad) | 31.483 | — | 0.448 | — |
| NumPy (vectorized GD) | — | 2,000.726 | — | 1.989 |
| Numba (parallel) | — | 131.056 | — | 1.342 |
| PyTorch (autograd GD) | — | 7,504.869 | — | 7.527 |
| JAX (jit + value_and_grad) | — | 4,876.106 | — | 4.983 |
| scikit-learn (L-BFGS solver) | — | 559.120 | — | 0.480 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.501 | 25.026 | 0.360 | 0.623 |
| JAX (sorted segment sum) | 6.796 | — | 0.205 | — |
| Parakeet (comprehension) | Not run on this backend | 24.421 | — | 0.271 |
| Parakeet (loop, 1T) | Not run on this backend | 24.649 | — | 0.290 |
| SciPy (scipy.sparse CSR) | — | 48.538 | — | 0.053 |
| Numba (parallel) | — | 14.691 | — | 0.908 |
| PyTorch (sparse CSR mm) | — | 19.296 | — | 0.035 |
| JAX (jit segment_sum) | — | 152.836 | — | 0.363 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.246 | 1.658 | 0.414 | 0.241 |
| JAX (batched anti-diagonals) | 4.715 | — | 0.177 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.012 | — | 0.239 |
| Numba (parallel) | — | 0.857 | — | 0.883 |
| NumPy (anti-diagonal batched) | — | 933.811 | — | 0.969 |
| PyTorch (anti-diagonal batched) | — | 164.735 | — | 0.169 |
| JAX (vmap + lax.scan) | — | 49.960 | — | 0.381 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.141 | 2.387 | 0.447 | 0.250 |
| JAX (jit + lax.scan) | 3.141 | 31.794 | 0.152 | 0.216 |
| NumPy (batched vectorized) | — | 342.043 | — | 0.348 |
| Numba (parallel) | — | 1.349 | — | 1.366 |
| PyTorch (batched vectorized) | — | 75.206 | — | 0.069 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.257 | 3.906 | 0.604 | 1.506 |
| Parakeet (par.map) | 0.252 | Not run on this backend | 0.322 | — |
| Parakeet (comprehension) | 0.243 | 4.121 | 0.302 | 0.178 |
| PyTorch (torch.compile) | 0.145 | — | 3.360 | — |
| PyTorch (eager) | 0.665 | — | 0.074 | — |
| JAX (jit) | 0.365 | — | 0.203 | — |
| Parakeet (par operators) | Not run on this backend | 3.672 | — | 0.189 |
| Parakeet (loop, 1T) | Not run on this backend | 3.726 | — | 0.178 |
| NumPy (broadcast) | — | 108.822 | — | 0.135 |
| Numba (parallel) | — | 1.839 | — | 0.833 |
| Numba (1T) | — | 79.834 | — | 0.298 |
| PyTorch (CPU) | — | 943.296 | — | 1.060 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.182 | Not run on this backend | 0.283 | — |
| Parakeet (comprehension) | 0.184 | 3.414 | 0.289 | 0.177 |
| JAX (jit) | 4.358 | — | 0.168 | — |
| Parakeet (par operators) | Not run on this backend | 3.414 | — | 0.177 |
| Parakeet (loop, 1T) | Not run on this backend | 80.106 | — | 0.226 |
| NumPy (vectorized) | — | 1,066.508 | — | 0.821 |
| Numba (parallel) | — | 5.901 | — | 0.538 |
| Numba (1T) | — | 75.597 | — | 0.263 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.408 | Not run on this backend | 0.538 | — |
| Parakeet (NumPy) | 0.412 | 1.143 | 0.511 | 0.196 |
| Parakeet (comprehension) | 0.412 | 1.198 | 0.532 | 0.208 |
| PyTorch (torch.compile) | 0.502 | — | 1.415 | — |
| JAX (jit) | 0.508 | — | 1.745 | — |
| Parakeet (par operators) | Not run on this backend | 1.213 | — | 0.199 |
| Parakeet (loop, 1T) | Not run on this backend | 17.254 | — | 0.267 |
| NumPy (broadcast) | — | 861.475 | — | 0.864 |
| Numba (parallel) | — | 1.767 | — | 0.461 |
| PyTorch (broadcast) | — | 269.674 | — | 0.272 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.512 | 6.187 | 0.536 | 0.309 |
| Parakeet (par.parfor) | 0.510 | Not run on this backend | 0.367 | — |
| Parakeet (comprehension) | 0.695 | 12.508 | 0.566 | 0.315 |
| PyTorch (torch.compile) | 0.334 | — | 5.701 | — |
| JAX (jit) | 2.315 | — | 0.131 | — |
| Parakeet (par operators) | Not run on this backend | 10.622 | — | 0.267 |
| Parakeet (loop, 1T) | Not run on this backend | 14.749 | — | 0.248 |
| NumPy (slicing) | — | 21.801 | — | 0.023 |
| Numba (parallel) | — | 1.775 | — | 0.447 |
| PyTorch (conv2d) | — | 44.586 | — | 0.069 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.383 | Not run on this backend | 0.592 | — |
| JAX (associative_scan) | 0.958 | — | 1.836 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.319 | — | 0.408 |
| Parakeet (SciPy lfilter) | Not run on this backend | 10.712 | — | 0.196 |
| Parakeet (1T) | Not run on this backend | 26.623 | — | 0.182 |
| SciPy (lfilter) | — | 56.184 | — | 0.207 |
| Numba (1T) | — | 20.366 | — | 0.146 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.520 | 13.024 | 1.048 | 0.469 |
| Parakeet (comprehension) | 1.528 | 13.227 | 0.848 | 0.451 |
| PyTorch (torch.compile) | 0.464 | — | 4.092 | — |
| JAX (jit) | 1.021 | — | 0.519 | — |
| Parakeet (loop, 1T) | Not run on this backend | 76.126 | — | 0.359 |
| NumPy (matmul + add.at) | — | 118.888 | — | 0.120 |
| Numba (parallel) | — | 8.632 | — | 2.688 |
| PyTorch (cdist + scatter) | — | 212.895 | — | 0.211 |
| scikit-learn (KMeans, 1 iter) | — | 46.996 | — | 0.081 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.26/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.535 | Not run on this backend | 0.595 | — |
| Parakeet (Biotite sequences to score) | 17.515 | 3.508 | 0.874 | 0.402 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.825 | — | 0.293 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.293 | — | 0.453 |
| Parakeet (traceback, 1T) | Not run on this backend | 15.061 | — | 0.620 |
| Biopython (C PairwiseAligner) | — | 13.585 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 21.402 | — | 0.023 |
| parasail (C SIMD) | — | 11.581 | — | 0.012 |
| Numba (parallel) | — | 0.339 | — | 1.122 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.004 | Not run on this backend | 0.952 | — |
| Parakeet (list[str] to result) | 4.944 | 1.629 | 0.708 | 0.270 |
| Parakeet (pandas Arrow strings to result) | 4.791 | 1.230 | 0.399 | 0.273 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.691 | — | 0.614 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.252 | — | 0.233 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.576 | — | 0.220 |
| edlib (C++ Myers) | — | 6.822 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.572 | — | 0.005 |
| Numba (parallel) | — | 0.135 | — | 2.056 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.325 | Not run on this backend | 1.826 | — |
| PyTorch (torch.compile float32) | 0.778 | — | 3.102 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 25.174 | — | 1.577 |
| Parakeet (tiled, 1T) | Not run on this backend | 49.762 | — | 0.420 |
| Parakeet (naive loop, 1T) | Not run on this backend | 51.724 | — | 0.203 |
| RDKit (C++ BulkTanimoto) | — | 275.094 | — | 0.273 |
| Numba (parallel) | — | 1.659 | — | 0.721 |
| SciPy (cdist jaccard) | — | 6,988.638 | — | 7.084 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.876 | Not run on this backend | 5.047 | — |
| Parakeet (comprehension) | 0.912 | Not run on this backend | 5.473 | — |
| Parakeet (Biotite atoms to result) | 1.758 | Not run on this backend | 4.736 | — |
| PyTorch (batched SVD) | 1.879 | 7.019 | 0.917 | 0.024 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.966 | — | 2.407 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.900 | — | 2.211 |
| Parakeet (naive loop, 1T) | Not run on this backend | 9.924 | — | 1.777 |
| NumPy (batched SVD) | — | 24.198 | — | 0.025 |
| Biotite (batched f32) | — | 23.962 | — | 0.026 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.802 | — | 2.439 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.423 | Not run on this backend | 0.332 | — |
| PyTorch (scatter_add) | 0.894 | — | 0.032 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 19.310 | — | 0.278 |
| Parakeet (scatter, 1T) | Not run on this backend | 19.735 | — | 0.193 |
| Parakeet (naive loop, 1T) | Not run on this backend | 18.240 | — | 0.193 |
| NumPy (6× bincount) | — | 38.392 | — | 0.043 |
| Numba (1T) | — | 7.895 | — | 0.225 |
| Numba (parallel) | — | 48.188 | — | 2.835 |
| PyTorch (scatter) | — | 28.279 | — | 0.026 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.189 | 2.250 | 0.722 | 0.355 |
| Parakeet (par.parfor) | 0.189 | 1.158 | 0.427 | 0.252 |
| Parakeet (NumPy) | 0.381 | 6.423 | 1.667 | 1.400 |
| Parakeet (Biotite atoms to result) | 1.870 | Not run on this backend | 6.074 | — |
| PyTorch (torch.compile) | 0.108 | — | 2.589 | — |
| JAX (jit) | 0.345 | — | 0.492 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.666 | — | 0.244 |
| NumPy (broadcast) | — | 36.836 | — | 0.042 |
| Biotite (dihedral) | — | 38.809 | — | 0.041 |
| Numba (parallel) | — | 0.362 | — | 0.834 |
| PyTorch (vectorized) | — | 13.241 | — | 0.016 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.825 | — | 4.680 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 4.098 | Not run on this backend | 0.494 | — |
| Parakeet (filter_pairs) | 3.490 | Not run on this backend | 0.573 | — |
| Parakeet (Biotite atoms to result) | 5.725 | 3.564 | 0.443 | 0.282 |
| PyTorch (cdist + nonzero) | 0.905 | — | 0.044 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.477 | — | 0.752 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.742 | — | 0.250 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.627 | — | 0.243 |
| Parakeet (loop, 1T) | Not run on this backend | 16.356 | — | 0.244 |
| SciPy (cKDTree.query_pairs) | — | 5.350 | — | 0.005 |
| Biotite (CellList) | — | 7.473 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 1.368 | — | 1.155 |
| SciPy (cdist full matrix) | — | 97.955 | — | 0.103 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 113.810 | 155.205 | 0.756 | 0.541 |
| Parakeet (FASTQ text pairs to result) | 177.683 | 133.520 | 0.780 | 0.497 |
| Parakeet (read comprehension) | Not run on this backend | 158.821 | — | 0.618 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 388.917 | — | 0.762 |
| Numba (parallel rolling) | — | 467.992 | — | 3.905 |
| Biotite (KmerAlphabet) | — | 5,393.448 | — | 8.756 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.926 | Not run on this backend | 1.045 | — |
| Parakeet (list[str] to result) | 7.628 | 3.748 | 0.304 | 0.177 |
| Parakeet (packed, multicore) | Not run on this backend | 1.031 | — | 0.519 |
| Parakeet (packed, 1T) | Not run on this backend | 8.563 | — | 0.451 |
| Numba (same unitig scoring, parallel) | — | 0.311 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 17.895 | Not run on this backend | 1.034 | — |
| Parakeet (list[str] to abundance) | 67.992 | 52.089 | 1.593 | 0.748 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.091 | — | 0.663 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 130.026 | — | 0.651 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 65.574 | — | 0.587 |
| Numba (parallel EC + EM) | — | 10.222 | — | 4.156 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.654 | 4.075 | 2.554 | 0.954 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.150 | — | 1.601 |
| Parakeet (1T) | Not run on this backend | 22.069 | — | 0.028 |
| Numba (parallel, 32T) | — | 13.882 | — | 11.120 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,844.911 | — | 1.848 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.360 | 1.526 | 0.929 | 0.625 |
| Parakeet (pandas, dense keys) | 1.572 | 2.013 | 0.558 | 0.898 |
| Parakeet (SeriesGroupBy .agg) | 1.727 | 2.022 | 0.383 | 0.499 |
| Parakeet (pandas, dynamic keys) | 11.492 | 2.845 | 1.065 | 0.959 |
| Parakeet (direct pd.DataFrame) | 13.321 | 14.054 | 0.719 | 0.958 |
| pandas (eager) | — | 18.610 | — | 0.029 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 61.649 | 52.677 | 1.240 | 1.314 |
| Parakeet (direct pd.DataFrame) | 63.695 | 64.072 | 1.063 | 1.283 |
| pandas (eager) | — | 35.708 | — | 0.041 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 25.074 | 19.433 | 0.902 | 1.093 |
| Parakeet (direct pd.DataFrame) | 28.630 | 22.075 | 0.617 | 0.733 |
| pandas (eager) | — | 7.851 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.026 | 1.653 | 0.419 | 0.326 |
| Parakeet (direct pd.DataFrame) | 1.966 | 2.638 | 0.271 | 0.343 |
| pandas (eager) | — | 4.372 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.228 | 1.957 | 0.691 | 0.782 |
| Parakeet (direct pd.Series) | 8.229 | 2.253 | 0.492 | 0.501 |
| pandas (eager) | — | 19.299 | — | 0.031 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.983 | 5.350 | 0.654 | 0.475 |
| Parakeet (direct pd.Series) | 14.180 | 5.545 | 0.460 | 0.323 |
| pandas (eager) | — | 37.753 | — | 0.027 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.318 | 1.746 | 0.398 | 0.426 |
| Parakeet (direct pd.Series Arrow) | 1.326 | 2.235 | 0.272 | 0.258 |
| pandas (eager, object str) | — | 16.430 | — | 0.019 |
| pandas (eager, pyarrow str) | — | 16.268 | — | 0.019 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.780 | 10.076 | 0.509 | 0.583 |
| Parakeet (direct pd.Series Float64) | 13.018 | 12.110 | 0.504 | 0.343 |
| pandas (eager) | — | 24.399 | — | 0.028 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.233 | 2.806 | 0.322 | 0.303 |
| Parakeet (direct pd.DataFrame) | 1.906 | 3.463 | 0.237 | 0.272 |
| pandas (eager) | — | 22.108 | — | 0.031 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.062 | 0.309 | 0.253 | 0.200 |
| Python class + NumPy (eager) | — | 1.519 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.613 | 2.226 | 0.217 | 0.154 |
| Parakeet (Alphabet LUT) | 1.692 | 1.039 | 0.210 | 0.160 |
| Parakeet (loop) | 1.276 | Not run on this backend | 0.222 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.482 | — | 0.191 |
| NumPy (broadcast) | — | 13.103 | — | 0.015 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 18.868 | 1.444 | 1.319 | 1.167 |
| pandas (eager) | — | 0.339 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.998 | 0.739 | 0.288 | 0.216 |
| pandas (eager) | — | 0.823 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.643 | 1.783 | 0.332 | 0.270 |
| pandas (eager) | — | 4.568 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.002 | 1.713 | 0.367 | 0.381 |
| pandas (eager) | — | 5.112 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.356 | 0.665 |
| Parakeet (comprehension) | 0.380 | 0.326 |
| Parakeet (par.* combinators) | 0.358 | 0.337 |
| Parakeet (par.map) | 0.375 | 0.330 |
| Parakeet (for loop) | 0.316 | 0.345 |
| Numba (parallel) | 0.038 | 0.948 |
| Faiss (IndexFlatL2) | 0.051 | 0.003 |
| SciPy (cKDTree) | 6.763 | 0.009 |
| scikit-learn (brute) | 1.003 | 0.017 |
| PyKeOps | 0.092 | 5.404 |
| PyTorch (cdist) | 188.149 | 0.240 |
| NumPy | 8.852 | 0.016 |
| JAX jit (blocked GEMM) | 0.515 | 0.182 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.148 | 0.339 |
| Parakeet (par.nn helpers) | 1.165 | 0.245 |
| Parakeet (comprehension) | 1.034 | 0.269 |
| Parakeet (par.* combinators) | 1.111 | 0.241 |
| Parakeet (for loop) | 0.948 | 0.244 |
| Numba (parallel) | 0.088 | 1.515 |
| PyKeOps | 0.163 | 5.463 |
| SciPy (cdist) | 1.230 | 0.010 |
| PyTorch (cdist) | 173.499 | 0.188 |
| NumPy | 9.631 | 0.011 |
| JAX jit (blocked GEMM) | 1.197 | 0.092 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.249 | 0.002 |
| Parakeet (comprehension) | 1.193 | 0.002 |
| Parakeet (par.* combinators) | 1.103 | 0.002 |
| Parakeet (par.map) | 1.203 | 0.002 |
| Parakeet (for loop) | 1.074 | 0.002 |
| Numba (parallel) | 2.715 | 0.003 |
| Faiss (IndexFlatL2) | 0.834 | 0.002 |
| SciPy (cKDTree) | 11.552 | 0.014 |
| scikit-learn (brute) | 17.319 | 0.018 |
| PyKeOps | 2.158 | 0.006 |
| PyTorch (cdist) | 180.767 | 0.189 |
| NumPy | 225.473 | 0.238 |
| JAX jit (blocked GEMM) | 3.848 | 0.084 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.852 | 0.006 |
| Parakeet (par.nn helpers) | 4.596 | 0.006 |
| Parakeet (comprehension) | 4.624 | 0.005 |
| Parakeet (par.* combinators) | 4.564 | 0.006 |
| Parakeet (for loop) | 3.885 | 0.005 |
| Numba (parallel) | 3.945 | 0.005 |
| PyKeOps | 4.098 | 0.006 |
| SciPy (cdist) | 84.046 | 0.080 |
| PyTorch (cdist) | 207.097 | 0.236 |
| NumPy | 274.704 | 0.271 |
| JAX jit (blocked GEMM) | 8.860 | 0.105 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.210 | 0.629 |
| Parakeet (par.nn helpers) | 1.210 | 0.615 |
| Parakeet (par.* combinators) | 1.241 | 0.697 |
| PyTorch SDPA | 497.641 | 0.477 |
| NumPy | 6.478 | 0.023 |
| JAX jit (causal SDPA) | 2.885 | 0.099 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.293 | 0.326 |
| Parakeet (par.nn helpers) | 1.290 | 0.325 |
| Parakeet (par.* combinators) | 1.256 | 0.349 |
| PyTorch (cross_entropy) | 0.410 | 0.011 |
| NumPy | 3.560 | 0.004 |
| JAX jit (blocked logsumexp) | 3.481 | 0.154 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.507 | 0.276 |
| Parakeet (comprehension) | 0.445 | 0.267 |
| Parakeet (NumPy broadcast) | 0.443 | 0.265 |
| Parakeet (for loop) | 0.453 | 0.259 |
| Numba (parallel) | 0.095 | 2.226 |
| Numba (serial) | 0.229 | 0.335 |
| PyTorch (scatter_add) | 0.415 | 0.001 |
| NumPy | 0.645 | 0.001 |
| JAX jit (segment sum) | 0.691 | 0.086 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.26 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`9f589a279e95`](https://github.com/iskandr/parakeet/commit/9f589a279e9594113a33af7de60a1dcdad18f6d7).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.26/benchmarks)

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
| Parakeet (planned) | 0.159 | 0.380 | 0.889 | 0.493 |
| Parakeet (source order) | 0.163 | 0.646 | 0.352 | 0.153 |
| JAX jit (factored) | 0.362 | 0.658 | 0.260 | 0.105 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.445 | 0.591 | 0.168 |
| Parakeet (source order) | 0.851 | 0.307 | 0.464 | 0.152 |
| JAX jit (factored) | 0.273 | 0.163 | 0.251 | 0.070 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.115 | 0.281 | 0.615 | 0.181 |
| Parakeet (source order) | 0.929 | 0.687 | 0.494 | 0.166 |
| JAX jit (factored) | 0.287 | 0.465 | 0.186 | 0.062 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.228 | 0.739 | 1.175 | 0.172 |
| Parakeet (separate projections) | 0.229 | 0.780 | 1.650 | 0.166 |
| JAX jit (factored) | 0.428 | 3.186 | 5.213 | 0.065 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.117 | Not run on this backend | 0.238 | — |
| Parakeet (NVRTC) | 0.118 | Not run on this backend | 0.100 | — |
| JAX jit | 0.310 | 0.825 | 0.123 | 0.015 |
| Parakeet (CPU) | Not run on this backend | 0.286 | — | 0.292 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.372 | 3.555 | 0.973 | 0.701 |
| JAX jit (sorted segment reductions) | 0.591 | 5.310 | 0.549 | 0.390 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.434 | 1.873 | 0.407 | 0.256 |
| JAX jit (rolling hyperplane JVP) | 3.303 | 6.622 | 0.294 | 0.273 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.520 | 1.498 | 0.722 | 0.564 |
| JAX jit (rolling hyperplanes) | 3.932 | 3.104 | 0.285 | 0.289 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.769 | 1.051 | 0.569 | 0.498 |
| Parakeet (Arrow input) | 4.518 | 6.958 | 0.355 | 0.185 |
| pandas Categorical | — | 0.061 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.109 | 2.043 | 0.241 | 0.151 |
| JAX jit (static dictionary) | 0.339 | 0.225 | 0.103 | 0.081 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.183 | 0.875 | 0.526 | 0.477 |
| JAX jit (packed gather) | 0.316 | 0.793 | 0.129 | 0.093 |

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
| Parakeet | 0.385 | 1.359 | 2.389 | 0.226 |
| PyTorch matmul | 0.042 | 73.487 | 0.225 | 0.073 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.378 | 1.921 | 1.547 | 0.227 |
| PyTorch matmul | 0.068 | 6.856 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.397 | 2.029 | 2.396 | 0.210 |
| PyTorch matmul | 0.033 | 74.034 | 0.171 | 0.075 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.394 | 0.881 | 1.558 | 0.217 |
| PyTorch matmul | 0.068 | 8.143 | 0.001 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.255 | 1.901 | 0.006 | 0.394 |
| PyTorch eager | 0.477 | 11.945 | 0.002 | 0.005 |
| torch.compile | 0.444 | 0.435 | 1.748 | 1.816 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.135 | 196.693 | 7.579 | 8.416 |
| PyTorch eager | 6.017 | 65.769 | 0.007 | 0.148 |
| torch.compile | 2.475 | 38.228 | 5.090 | 4.093 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.418 | 2.884 | 3.022 | 0.826 |
| PyTorch eager | 0.071 | 0.256 | 0.133 | 0.033 |
| torch.compile | 0.118 | 0.213 | 4.209 | 4.082 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.477 | 1.990 | 3.381 | 0.735 |
| xarray with CuPy | 0.576 | — | 0.299 | — |
| xarray with NumPy | — | 3.667 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.778 | 2.093 | 0.698 | 1.597 |
| xarray with CuPy | 0.798 | — | 0.150 | — |
| xarray with NumPy | — | 9.088 | — | 0.014 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.245 | 2.580 | 0.471 | 0.295 |
| CuPy sparse | 0.592 | — | 10.472 | — |
| SciPy sparse | — | 6.473 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.391 | 1.712 | 0.524 | 0.323 |
| CuPy | 1.716 | — | 7.094 | — |
| Parakeet (Arrow batch to result) | 1.787 | 2.334 | 0.003 | 0.002 |
| NumPy | — | 0.458 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 18.115 | 12.514 | 3.862 | 0.887 |
| CuPy | 0.941 | — | 1.319 | — |
| NumPy | — | 3.499 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.153 | 0.675 | 2.014 | 0.940 |
| CuPy | 0.900 | — | 2.159 | — |
| NumPy | — | 7.473 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.398 | 1.012 | 0.686 | 0.549 |
| CuPy | 0.521 | — | 1.296 | — |
| NumPy | — | 0.644 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.730 | 1.639 | 0.442 |
| CuPy | 0.310 | — | 0.344 | — |
| NumPy | — | 0.407 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.395 | 1.446 | 0.886 | 0.730 |
| CuPy | 0.902 | — | 0.109 | — |
| NumPy | — | 1.167 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.368 | 1.021 | 0.251 |
| CuPy | 0.128 | — | 0.311 | — |
| NumPy | — | 0.311 | — | 0.000 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 0.141 | 0.249 | 0.153 |
| RDKit bulk (CPU) | 0.031 | 0.021 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.767 | 8.115 | 0.011 | 0.009 |
| RDKit parse and bulk (CPU) | 5.670 | 5.193 | 0.006 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.26/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.198 | 0.717 | 0.662 | 0.546 |
| JAX ragged_dot | 0.411 | 5.306 | 3.823 | 0.145 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.189 | 0.386 | 0.260 | 0.194 |
| CuPy | 0.428 | — | 0.761 | — |
| NumPy | — | 1.458 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.176 | 0.251 | 0.234 | 0.160 |
| CuPy | 0.262 | — | 0.218 | — |
| NumPy | — | 0.865 | — | 0.001 |

<!-- end measurements -->
