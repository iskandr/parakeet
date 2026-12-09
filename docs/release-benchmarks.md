# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.104 | 455.252 | 1.266 | 1.383 |
| Parakeet (comprehension) | 29.646 | 467.595 | 0.312 | 0.992 |
| Parakeet (par.* combinators) | 31.559 | 435.126 | 0.832 | 0.832 |
| Parakeet (par.map) | 29.671 | 485.060 | 0.299 | 0.931 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.625 | — | 0.298 | — |
| torch.compile | 18.205 | — | 5.845 | — |
| torch.compile (broadcast) | 76.009 | — | 6.847 | — |
| JAX jit | 130.166 | — | 0.378 | — |
| JAX jit (blocked GEMM) | 24.447 | 1,259.148 | 2.405 | 1.105 |
| Faiss (IndexFlatL2) | 17.129 | 234.502 | 0.094 | 0.352 |
| PyKeOps | 42.799 | 1,335.011 | 0.167 | 8.396 |
| Numba (parallel) | — | 1,932.588 | — | 3.500 |
| SciPy (cKDTree) | — | 3,778.932 | — | 4.019 |
| scikit-learn (brute) | — | 10,861.261 | — | 11.334 |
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
| Parakeet (NumPy style) · untiled | 8.935 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.617 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.035 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.696 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.545 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.916 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.678 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.986 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.791 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.151 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.461 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.010 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.323 | 2,099.347 | 2.068 | 2.626 |
| Parakeet (par.nn helpers) | 68.951 | 2,063.858 | 0.339 | 2.323 |
| Parakeet (comprehension) | 68.204 | 2,014.466 | 1.054 | 2.369 |
| Parakeet (par.* combinators) | 68.414 | 2,031.033 | 0.334 | 2.306 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.908 | — | 0.088 | — |
| torch.compile | 35.168 | — | 3.955 | — |
| torch.compile (broadcast) | 93.254 | — | 3.335 | — |
| JAX jit | 148.235 | — | 7.579 | — |
| JAX jit (blocked GEMM) | 48.963 | 5,640.846 | 1.579 | 6.841 |
| PyKeOps | 46.543 | 2,702.395 | 0.141 | 9.464 |
| Numba (parallel) | — | 2,603.878 | — | 4.617 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 22.315 | 452.198 | 3.011 | 0.988 |
| Parakeet (par.nn helpers) | 19.949 | 468.288 | 0.260 | 0.920 |
| Parakeet (par.* combinators) | 15.047 | 465.578 | 2.988 | 1.108 |
| CuPy | 122.817 | — | 5.489 | — |
| PyTorch SDPA | 13.288 | 110,338.409 | 0.065 | 127.768 |
| torch.compile | 13.321 | — | 0.113 | — |
| JAX jit | 22.745 | — | 3.695 | — |
| JAX jit (causal SDPA) | 22.520 | 2,307.820 | 0.550 | 2.094 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.467 | 14.669 | 0.472 | 0.660 |
| Parakeet (comprehension) | 13.432 | 16.405 | 0.399 | 0.338 |
| Parakeet (NumPy broadcast) | 13.392 | 13.627 | 0.293 | 0.336 |
| Parakeet (for loop) | 13.368 | 14.611 | 0.319 | 0.326 |
| CuPy | 26.350 | — | 0.952 | — |
| PyTorch (scatter_add) | 26.339 | 64.494 | 0.066 | 0.091 |
| torch.compile | 13.231 | — | 1.003 | — |
| JAX jit | 13.163 | — | 0.176 | — |
| JAX jit (segment sum) | 25.427 | 66.702 | 0.153 | 0.181 |
| Numba (parallel) | — | 10.737 | — | 2.718 |
| Numba (serial) | — | 41.907 | — | 0.431 |
| NumPy | — | 128.326 | — | 0.115 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 111.650 | Not run on this backend | 1.706 | — |
| Parakeet (BFS->DFS, CUDA) | 119.142 | Not run on this backend | 1.273 | — |
| XGBoost (CUDA hist, 1 tree) | 5.976 | — | 0.093 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 24.986 | — | 1.013 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 14.290 | — | 1.105 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 21.745 | — | 0.919 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.367 | — | 1.249 |
| scikit-learn (HistGB) | — | 70.733 | — | 0.128 |
| LightGBM (1 tree) | — | 4.672 | — | 0.044 |
| XGBoost (hist, 1 tree) | — | 3.593 | — | 0.026 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 69.636 | Not run on this backend | 0.086 | — |
| Parakeet (BFS->DFS, CUDA) | 76.854 | Not run on this backend | 0.078 | — |
| XGBoost (CUDA hist, 1 tree) | 11.374 | — | 0.022 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.320 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 6.530 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.909 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.040 | — | 0.007 |
| scikit-learn (HistGB) | — | 57.896 | — | 0.078 |
| LightGBM (1 tree) | — | 7.672 | — | 0.030 |
| XGBoost (hist, 1 tree) | — | 2.971 | — | 0.038 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.594 | 2,264.721 | 1.938 | 2.888 |
| Parakeet (par.nn helpers) | 37.523 | 2,202.626 | 0.242 | 2.532 |
| Parakeet (par.* combinators) | 37.457 | 2,269.549 | 0.573 | 2.512 |
| CuPy | 74.813 | — | 0.649 | — |
| PyTorch (cross_entropy) | 19.924 | 932.508 | 0.022 | 1.084 |
| torch.compile | 12.885 | — | 1.938 | — |
| JAX jit | 15.485 | — | 4.589 | — |
| JAX jit (blocked logsumexp) | 21.747 | 2,183.454 | 0.861 | 2.283 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.410 | 30.775 | 0.554 | 0.152 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.406 | 41.391 | 8.271 | 7.783 | 5.6e-08 | 9.2e-08 | 135 |
| Parakeet par.nn.Module FP32 | 2.515 | 37.536 | 4.810 | 7.380 | 4.9e-08 | 9e-08 | 104 |
| Parakeet NumPy functional TF32 | 2.035 | Not run on this backend | 7.045 | — | 7.3e-05 | — | 115 |
| Parakeet par.nn.Module TF32 | 2.185 | Not run on this backend | 4.811 | — | 7.2e-05 | — | 104 |
| torch.compile FP32 | 3.245 | 33.372 | 12.713 | 25.629 | 5.4e-08 | 1e-07 | — |
| torch.compile TF32 | 3.155 | — | 4.985 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.364 | — | 8.406 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.248 | 34.575 | 20.221 | 1.341 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.823 | — | 6.348 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.243 | 176.459 | 0.055 | 0.534 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.469 | 592.978 | 8.848 | 15.773 | 2.1e-07 | 1.9e-07 | 214 |
| Parakeet par.nn.Module FP32 | 13.672 | 457.907 | 6.643 | 14.362 | 2.1e-07 | 2e-07 | 195 |
| Parakeet NumPy functional TF32 | 6.016 | Not run on this backend | 6.813 | — | 7.8e-05 | — | 214 |
| Parakeet par.nn.Module TF32 | 6.606 | Not run on this backend | 4.715 | — | 7.8e-05 | — | 195 |
| torch.compile FP32 | 8.355 | 163.269 | 11.281 | 13.119 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.282 | — | 8.175 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.536 | — | 8.592 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.175 | 235.609 | 29.215 | 1.275 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.452 | — | 8.396 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.810 | 1,057.443 | 0.116 | 1.895 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 58.303 | 2,389.314 | 9.002 | 27.522 | 1.8e-07 | 1.2e-07 | 313 |
| Parakeet par.nn.Module FP32 | 55.506 | 2,248.982 | 8.910 | 27.665 | 1.8e-07 | 1.2e-07 | 286 |
| Parakeet NumPy functional TF32 | 24.557 | Not run on this backend | 6.675 | — | 8.1e-05 (5 outlier leaves) | — | 307 |
| Parakeet par.nn.Module TF32 | 25.461 | Not run on this backend | 5.830 | — | 8.2e-05 (4 outlier leaves) | — | 280 |
| torch.compile FP32 | 44.215 | 893.121 | 13.845 | 17.744 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.008 | — | 11.339 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.894 | — | 10.047 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.374 | 1,186.493 | 32.479 | 2.539 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.579 | — | 9.891 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.2/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.912 | 0.582 |
| Parakeet TF32 PTX | 6.299 | 16.731 |
| Parakeet TF32 NVRTC | 6.854 | 13.758 |
| Parakeet TF32 nvcc | 7.197 | 14.090 |
| torch.compile FP32 | 10.013 | 2.380 |
| torch.compile TF32 | 5.536 | 0.641 |
| torch.compile SDPA TF32 | 5.611 | 0.628 |
| JAX jit FP32 | 11.105 | 29.449 |
| JAX jit TF32 | 5.996 | 8.272 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.843 | 1,461.210 | 0.559 | 4.153 |
| Parakeet (2D comprehension) | 24.570 | 1,325.685 | 0.310 | 1.492 |
| PyTorch (CUDA eager) | 301.515 | — | 0.364 | — |
| PyTorch (CUDA torch.compile) | 16.227 | — | 113.058 | — |
| JAX (CUDA jit) | 27.004 | — | 5.539 | — |
| Numba (parallel) | — | 1,198.226 | — | 2.100 |
| PyTorch (shifted stencil) | — | 17,432.035 | — | 16.614 |
| JAX (jit shifted stencil) | — | 2,531.200 | — | 3.512 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.836 | 1,116.745 | 2.712 | 1.798 |
| Parakeet (online parfor, O(N) mem) | 847.194 | 1,514.246 | 1.305 | 2.147 |
| PyTorch (CUDA eager) | 46.277 | — | 0.244 | — |
| PyTorch (CUDA torch.compile) | 16.030 | — | 23.914 | — |
| JAX (CUDA jit) | 12.370 | — | 4.054 | — |
| SciPy (cdist + logsumexp) | — | 27,623.939 | — | 28.106 |
| Numba (parallel online) | — | 1,175.611 | — | 3.333 |
| PyTorch (cdist + logsumexp) | — | 2,996.136 | — | 3.163 |
| JAX (jit + logsumexp) | — | 1,533.266 | — | 1.640 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.858 | 647.571 | 0.254 | 0.844 |
| Parakeet (NumPy vectorized) | 12.455 | 739.503 | 0.542 | 1.123 |
| PyTorch (CUDA eager) | 869.342 | — | 0.870 | — |
| JAX (CUDA jit) | 34.740 | — | 0.180 | — |
| NumPy (vectorized RK4) | — | 28,182.553 | — | 29.453 |
| Numba (parallel) | — | 663.426 | — | 1.425 |
| PyTorch (vectorized RK4) | — | 9,530.422 | — | 8.512 |
| JAX (jit + fori_loop) | — | 5,224.535 | — | 5.115 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.939 | 1,163.759 | 1.469 | 1.493 |
| Parakeet (par.value_and_grad) | 68.286 | 3,190.662 | 0.788 | 3.972 |
| Parakeet (closed-form grad) | 68.149 | 2,986.291 | 0.668 | 3.265 |
| PyTorch (CUDA autograd) | 34.900 | — | 0.133 | — |
| JAX (CUDA jit + value_and_grad) | 31.150 | — | 0.401 | — |
| NumPy (vectorized GD) | — | 2,461.223 | — | 2.436 |
| Numba (parallel) | — | 130.455 | — | 1.563 |
| PyTorch (autograd GD) | — | 6,384.555 | — | 6.635 |
| JAX (jit + value_and_grad) | — | 3,728.786 | — | 4.775 |
| scikit-learn (L-BFGS solver) | — | 674.133 | — | 0.515 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.157 | 27.085 | 0.321 | 1.034 |
| JAX (sorted segment sum) | 6.582 | — | 0.168 | — |
| Parakeet (comprehension) | Not run on this backend | 20.057 | — | 0.308 |
| Parakeet (loop, 1T) | Not run on this backend | 23.335 | — | 0.329 |
| SciPy (scipy.sparse CSR) | — | 54.846 | — | 0.059 |
| Numba (parallel) | — | 17.567 | — | 1.141 |
| PyTorch (sparse CSR mm) | — | 22.143 | — | 0.045 |
| JAX (jit segment_sum) | — | 164.860 | — | 0.420 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.092 | 1.559 | 0.351 | 0.299 |
| JAX (batched anti-diagonals) | 4.539 | — | 0.156 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.561 | — | 0.287 |
| Numba (parallel) | — | 0.965 | — | 1.221 |
| NumPy (anti-diagonal batched) | — | 1,081.915 | — | 1.087 |
| PyTorch (anti-diagonal batched) | — | 193.564 | — | 0.187 |
| JAX (vmap + lax.scan) | — | 58.072 | — | 0.438 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.261 | 2.758 | 0.403 | 0.317 |
| JAX (jit + lax.scan) | 3.603 | 39.016 | 0.147 | 0.263 |
| NumPy (batched vectorized) | — | 390.546 | — | 0.402 |
| Numba (parallel) | — | 2.336 | — | 1.794 |
| PyTorch (batched vectorized) | — | 84.478 | — | 0.086 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.202 | 4.598 | 0.455 | 2.716 |
| Parakeet (par.map) | 0.205 | Not run on this backend | 0.260 | — |
| Parakeet (comprehension) | 0.212 | 4.894 | 0.244 | 0.230 |
| PyTorch (torch.compile) | 0.137 | — | 2.830 | — |
| PyTorch (eager) | 0.662 | — | 0.054 | — |
| JAX (jit) | 0.328 | — | 0.162 | — |
| Parakeet (par operators) | Not run on this backend | 4.190 | — | 0.245 |
| Parakeet (loop, 1T) | Not run on this backend | 4.635 | — | 0.216 |
| NumPy (broadcast) | — | 130.984 | — | 0.154 |
| Numba (parallel) | — | 2.472 | — | 1.084 |
| Numba (1T) | — | 93.069 | — | 0.369 |
| PyTorch (CPU) | — | 1,206.778 | — | 1.344 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.170 | Not run on this backend | 0.218 | — |
| Parakeet (comprehension) | 0.170 | 3.743 | 0.257 | 0.201 |
| JAX (jit) | 4.241 | — | 0.118 | — |
| Parakeet (par operators) | Not run on this backend | 3.595 | — | 0.215 |
| Parakeet (loop, 1T) | Not run on this backend | 91.947 | — | 0.294 |
| NumPy (vectorized) | — | 1,340.980 | — | 0.840 |
| Numba (parallel) | — | 6.375 | — | 0.627 |
| Numba (1T) | — | 86.097 | — | 0.297 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.392 | Not run on this backend | 0.463 | — |
| Parakeet (NumPy) | 0.395 | 1.198 | 0.446 | 0.235 |
| Parakeet (comprehension) | 0.390 | 1.170 | 0.453 | 0.250 |
| PyTorch (torch.compile) | 0.487 | — | 1.158 | — |
| JAX (jit) | 0.408 | — | 1.661 | — |
| Parakeet (par operators) | Not run on this backend | 1.217 | — | 0.248 |
| Parakeet (loop, 1T) | Not run on this backend | 18.864 | — | 0.325 |
| NumPy (broadcast) | — | 992.166 | — | 0.988 |
| Numba (parallel) | — | 1.888 | — | 0.564 |
| PyTorch (broadcast) | — | 322.440 | — | 0.363 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.488 | 17.099 | 0.362 | 0.395 |
| Parakeet (par.parfor) | 0.481 | Not run on this backend | 0.291 | — |
| Parakeet (comprehension) | 0.670 | 31.877 | 0.405 | 0.458 |
| PyTorch (torch.compile) | 0.291 | — | 3.510 | — |
| JAX (jit) | 2.139 | — | 0.108 | — |
| Parakeet (par operators) | Not run on this backend | 21.936 | — | 0.367 |
| Parakeet (loop, 1T) | Not run on this backend | 19.974 | — | 0.334 |
| NumPy (slicing) | — | 27.467 | — | 0.032 |
| Numba (parallel) | — | 2.570 | — | 0.529 |
| PyTorch (conv2d) | — | 66.309 | — | 0.087 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.394 | Not run on this backend | 0.414 | — |
| JAX (associative_scan) | 0.876 | — | 1.479 | — |
| Parakeet (parallel scan) | Not run on this backend | 16.145 | — | 0.291 |
| Parakeet (SciPy lfilter) | Not run on this backend | 15.785 | — | 0.351 |
| Parakeet (1T) | Not run on this backend | 34.485 | — | 0.222 |
| SciPy (lfilter) | — | 68.115 | — | 0.067 |
| Numba (1T) | — | 26.691 | — | 0.156 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.523 | 14.163 | 0.812 | 0.537 |
| Parakeet (comprehension) | 1.535 | 13.835 | 0.723 | 0.572 |
| PyTorch (torch.compile) | 0.434 | — | 1.975 | — |
| JAX (jit) | 0.844 | — | 0.489 | — |
| Parakeet (loop, 1T) | Not run on this backend | 97.138 | — | 0.425 |
| NumPy (matmul + add.at) | — | 148.965 | — | 0.141 |
| Numba (parallel) | — | 9.721 | — | 3.574 |
| PyTorch (cdist + scatter) | — | 288.448 | — | 0.274 |
| scikit-learn (KMeans, 1 iter) | — | 75.123 | — | 0.132 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.288 | Not run on this backend | 0.478 | — |
| Parakeet (Biotite sequences to score) | 15.991 | 5.133 | 0.647 | 0.643 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.133 | — | 0.396 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.647 | — | 0.624 |
| Parakeet (traceback, 1T) | Not run on this backend | 19.483 | — | 0.577 |
| Biopython (C PairwiseAligner) | — | 16.159 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 25.609 | — | 0.028 |
| parasail (C SIMD) | — | 14.281 | — | 0.014 |
| Numba (parallel) | — | 2.445 | — | 1.424 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.168 | Not run on this backend | 0.798 | — |
| Parakeet (list[str] to result) | 5.176 | 2.360 | 0.583 | 0.405 |
| Parakeet (pandas Arrow strings to result) | 4.132 | 1.655 | 0.329 | 0.396 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.968 | — | 0.889 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.382 | — | 0.337 |
| Parakeet (naive DP, multicore) | Not run on this backend | 5.136 | — | 0.307 |
| edlib (C++ Myers) | — | 7.447 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.096 | — | 0.005 |
| Numba (parallel) | — | 0.157 | — | 2.736 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.306 | Not run on this backend | 1.545 | — |
| PyTorch (torch.compile float32) | 0.761 | — | 2.670 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 34.733 | — | 2.838 |
| Parakeet (tiled, 1T) | Not run on this backend | 55.252 | — | 0.481 |
| Parakeet (naive loop, 1T) | Not run on this backend | 62.436 | — | 0.253 |
| RDKit (C++ BulkTanimoto) | — | 320.149 | — | 0.347 |
| Numba (parallel) | — | 1.969 | — | 0.835 |
| SciPy (cdist jaccard) | — | 8,064.749 | — | 8.444 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.831 | Not run on this backend | 4.293 | — |
| Parakeet (comprehension) | 0.872 | Not run on this backend | 4.371 | — |
| Parakeet (Biotite atoms to result) | 1.717 | Not run on this backend | 4.365 | — |
| PyTorch (batched SVD) | 1.794 | 7.537 | 0.765 | 0.049 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.235 | — | 3.110 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.005 | — | 2.859 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.436 | — | 2.349 |
| NumPy (batched SVD) | — | 27.212 | — | 0.028 |
| Biotite (batched f32) | — | 28.849 | — | 0.030 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.450 | — | 3.068 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.393 | Not run on this backend | 0.282 | — |
| PyTorch (scatter_add) | 0.854 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 31.950 | — | 0.388 |
| Parakeet (scatter, 1T) | Not run on this backend | 35.739 | — | 0.280 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.047 | — | 0.247 |
| NumPy (6× bincount) | — | 41.762 | — | 0.063 |
| Numba (1T) | — | 8.537 | — | 0.321 |
| Numba (parallel) | — | 87.709 | — | 3.490 |
| PyTorch (scatter) | — | 29.119 | — | 0.029 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.157 | 2.022 | 0.609 | 0.423 |
| Parakeet (par.parfor) | 0.151 | 1.215 | 0.362 | 0.306 |
| Parakeet (NumPy) | 0.366 | 6.079 | 1.349 | 1.344 |
| Parakeet (Biotite atoms to result) | 1.556 | Not run on this backend | 4.234 | — |
| PyTorch (torch.compile) | 0.090 | — | 1.689 | — |
| JAX (jit) | 0.242 | — | 0.415 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.309 | — | 0.513 |
| NumPy (broadcast) | — | 35.418 | — | 0.045 |
| Biotite (dihedral) | — | 48.492 | — | 0.050 |
| Numba (parallel) | — | 0.412 | — | 1.009 |
| PyTorch (vectorized) | — | 13.752 | — | 0.018 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.150 | — | 4.542 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.636 | Not run on this backend | 0.429 | — |
| Parakeet (filter_pairs) | 3.122 | Not run on this backend | 0.498 | — |
| Parakeet (Biotite atoms to result) | 6.055 | 4.540 | 0.393 | 0.351 |
| PyTorch (cdist + nonzero) | 0.899 | — | 0.038 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.663 | — | 0.910 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.129 | — | 0.341 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.289 | — | 0.318 |
| Parakeet (loop, 1T) | Not run on this backend | 20.736 | — | 0.325 |
| SciPy (cKDTree.query_pairs) | — | 7.136 | — | 0.012 |
| Biotite (CellList) | — | 9.330 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.727 | — | 1.525 |
| SciPy (cdist full matrix) | — | 120.560 | — | 0.123 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 137.776 | 182.269 | 0.750 | 0.677 |
| Parakeet (FASTQ text pairs to result) | 202.391 | 162.365 | 0.746 | 0.629 |
| Parakeet (read comprehension) | Not run on this backend | 173.710 | — | 0.714 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 581.013 | — | 1.037 |
| Numba (parallel rolling) | — | 536.763 | — | 4.293 |
| Biotite (KmerAlphabet) | — | 6,817.097 | — | 10.449 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.772 | Not run on this backend | 0.867 | — |
| Parakeet (list[str] to result) | 7.919 | 4.047 | 0.277 | 0.214 |
| Parakeet (packed, multicore) | Not run on this backend | 1.182 | — | 0.649 |
| Parakeet (packed, 1T) | Not run on this backend | 9.537 | — | 0.548 |
| Numba (same unitig scoring, parallel) | — | 0.411 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.982 | Not run on this backend | 0.894 | — |
| Parakeet (list[str] to abundance) | 56.731 | 54.966 | 1.185 | 0.910 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.278 | — | 0.767 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 134.451 | — | 0.735 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 75.568 | — | 0.697 |
| Numba (parallel EC + EM) | — | 11.468 | — | 5.251 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.378 | 4.462 | 2.459 | 1.157 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.872 | — | 2.232 |
| Parakeet (1T) | Not run on this backend | 28.272 | — | 0.035 |
| Numba (parallel, 32T) | — | 13.249 | — | 13.789 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,124.140 | — | 2.131 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.353 | 1.841 | 0.848 | 0.757 |
| Parakeet (pandas, dense keys) | 1.331 | 2.218 | 0.464 | 0.953 |
| Parakeet (SeriesGroupBy .agg) | 1.330 | 2.135 | 0.323 | 0.587 |
| Parakeet (pandas, dynamic keys) | 10.274 | 20.079 | 0.890 | 1.133 |
| Parakeet (direct pd.DataFrame) | 10.331 | 20.277 | 0.607 | 1.118 |
| pandas (eager) | — | 26.372 | — | 0.039 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.263 | 20.620 | 1.069 | 1.462 |
| Parakeet (direct pd.DataFrame) | 22.405 | 34.959 | 0.818 | 1.479 |
| pandas (eager) | — | 46.606 | — | 0.047 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 19.286 | 20.463 | 0.658 | 1.175 |
| Parakeet (direct pd.DataFrame) | 21.840 | 24.254 | 0.589 | 0.804 |
| pandas (eager) | — | 8.918 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.179 | 1.878 | 0.277 | 0.347 |
| Parakeet (direct pd.DataFrame) | 1.685 | 3.316 | 0.208 | 0.276 |
| pandas (eager) | — | 5.104 | — | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.728 | 1.804 | 0.314 | 0.592 |
| Parakeet (direct pd.Series) | 9.015 | 2.269 | 0.210 | 0.290 |
| pandas (eager) | — | 21.899 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.328 | 5.373 | 0.550 | 0.580 |
| Parakeet (direct pd.Series) | 12.937 | 5.637 | 0.399 | 0.398 |
| pandas (eager) | — | 42.911 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.376 | 2.226 | 0.343 | 0.526 |
| Parakeet (direct pd.Series Arrow) | 1.523 | 2.292 | 0.232 | 0.330 |
| pandas (eager, object str) | — | 18.415 | — | 0.025 |
| pandas (eager, pyarrow str) | — | 20.309 | — | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.143 | 10.377 | 0.452 | 0.786 |
| Parakeet (direct pd.Series Float64) | 14.125 | 12.664 | 0.346 | 0.429 |
| pandas (eager) | — | 28.905 | — | 0.037 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.272 | 3.007 | 0.279 | 0.406 |
| Parakeet (direct pd.DataFrame) | 1.702 | 3.886 | 0.211 | 0.373 |
| pandas (eager) | — | 27.760 | — | 0.046 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.960 | 0.350 | 0.215 | 0.279 |
| Python class + NumPy (eager) | — | 1.591 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.666 | 2.600 | 0.189 | 0.214 |
| Parakeet (Alphabet LUT) | 1.652 | 1.171 | 0.182 | 0.219 |
| Parakeet (loop) | 1.127 | Not run on this backend | 0.181 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.522 | — | 0.251 |
| NumPy (broadcast) | — | 18.028 | — | 0.015 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.470 | 1.790 | 1.157 | 1.452 |
| pandas (eager) | — | 0.489 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.084 | 0.896 | 0.249 | 0.278 |
| pandas (eager) | — | 1.210 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.519 | 2.245 | 0.273 | 0.342 |
| pandas (eager) | — | 5.004 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.095 | 1.667 | 0.312 | 0.435 |
| pandas (eager) | — | 5.932 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.408 | 0.835 |
| Parakeet (comprehension) | 0.420 | 0.442 |
| Parakeet (par.* combinators) | 0.445 | 0.435 |
| Parakeet (par.map) | 0.434 | 0.415 |
| Parakeet (for loop) | 0.414 | 0.425 |
| Numba (parallel) | 0.062 | 1.164 |
| Faiss (IndexFlatL2) | 0.078 | 0.004 |
| SciPy (cKDTree) | 9.331 | 0.049 |
| scikit-learn (brute) | 1.262 | 0.020 |
| PyKeOps | 0.116 | 6.810 |
| PyTorch (cdist) | 240.332 | 0.340 |
| NumPy | 9.464 | 0.025 |
| JAX jit (blocked GEMM) | 0.644 | 0.230 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.109 | 0.427 |
| Parakeet (par.nn helpers) | 1.013 | 0.280 |
| Parakeet (comprehension) | 1.025 | 0.308 |
| Parakeet (par.* combinators) | 0.999 | 0.279 |
| Parakeet (for loop) | 0.892 | 0.286 |
| Numba (parallel) | 0.162 | 1.983 |
| PyKeOps | 0.239 | 6.845 |
| SciPy (cdist) | 1.476 | 0.018 |
| PyTorch (cdist) | 227.880 | 0.257 |
| NumPy | 10.616 | 0.012 |
| JAX jit (blocked GEMM) | 1.345 | 0.106 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.539 | 0.003 |
| Parakeet (comprehension) | 1.468 | 0.002 |
| Parakeet (par.* combinators) | 1.406 | 0.002 |
| Parakeet (par.map) | 1.500 | 0.002 |
| Parakeet (for loop) | 1.318 | 0.002 |
| Numba (parallel) | 3.220 | 0.004 |
| Faiss (IndexFlatL2) | 1.189 | 0.009 |
| SciPy (cKDTree) | 13.376 | 0.016 |
| scikit-learn (brute) | 19.979 | 0.022 |
| PyKeOps | 2.332 | 0.005 |
| PyTorch (cdist) | 227.589 | 0.250 |
| NumPy | 259.936 | 0.276 |
| JAX jit (blocked GEMM) | 5.681 | 0.101 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.900 | 0.005 |
| Parakeet (par.nn helpers) | 4.074 | 0.005 |
| Parakeet (comprehension) | 4.388 | 0.006 |
| Parakeet (par.* combinators) | 4.236 | 0.006 |
| Parakeet (for loop) | 4.420 | 0.006 |
| Numba (parallel) | 4.583 | 0.009 |
| PyKeOps | 4.805 | 0.007 |
| SciPy (cdist) | 87.834 | 0.089 |
| PyTorch (cdist) | 251.419 | 0.246 |
| NumPy | 311.589 | 0.327 |
| JAX jit (blocked GEMM) | 12.025 | 0.125 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.962 | 0.465 |
| Parakeet (par.nn helpers) | 2.008 | 0.452 |
| Parakeet (par.* combinators) | 1.897 | 0.579 |
| PyTorch SDPA | 610.163 | 0.676 |
| NumPy | 7.402 | 0.031 |
| JAX jit (causal SDPA) | 3.331 | 0.115 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.921 | 0.361 |
| Parakeet (par.nn helpers) | 1.897 | 0.343 |
| Parakeet (par.* combinators) | 1.921 | 0.407 |
| PyTorch (cross_entropy) | 1.522 | 0.066 |
| NumPy | 4.679 | 0.005 |
| JAX jit (blocked logsumexp) | 5.062 | 0.185 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.672 | 0.368 |
| Parakeet (comprehension) | 0.696 | 0.372 |
| Parakeet (NumPy broadcast) | 0.586 | 0.376 |
| Parakeet (for loop) | 0.665 | 0.683 |
| Numba (parallel) | 0.140 | 2.910 |
| Numba (serial) | 0.335 | 0.423 |
| PyTorch (scatter_add) | 0.655 | 0.008 |
| NumPy | 0.788 | 0.001 |
| JAX jit (segment sum) | 1.125 | 0.173 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.2 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`6dfdd9fdff80`](https://github.com/iskandr/parakeet/commit/6dfdd9fdff80da2802c3603d1f11443f14e4194b).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.2/benchmarks)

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
| Parakeet (planned) | 0.144 | 0.591 | 0.747 | 0.607 |
| Parakeet (source order) | 0.145 | 0.581 | 0.298 | 0.194 |
| JAX jit (factored) | 0.214 | 0.732 | 0.210 | 0.145 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.089 | 0.421 | 0.522 | 0.216 |
| Parakeet (source order) | 0.829 | 0.354 | 0.407 | 0.192 |
| JAX jit (factored) | 0.176 | 0.210 | 0.182 | 0.086 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.101 | 0.382 | 0.508 | 0.221 |
| Parakeet (source order) | 0.909 | 0.831 | 0.419 | 0.203 |
| JAX jit (factored) | 0.172 | 0.515 | 0.172 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.212 | 1.492 | 1.058 | 0.207 |
| Parakeet (separate projections) | 0.225 | 1.533 | 1.476 | 0.206 |
| JAX jit (factored) | 0.362 | 3.741 | 4.650 | 0.065 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.096 | Not run on this backend | 0.213 | — |
| Parakeet (NVRTC) | 0.111 | Not run on this backend | 0.086 | — |
| JAX jit | 0.204 | 0.669 | 0.082 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.198 | — | 0.253 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.295 | 4.694 | 0.767 | 0.858 |
| JAX jit (sorted segment reductions) | 0.490 | 5.882 | 0.398 | 0.475 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.378 | 2.006 | 0.343 | 0.311 |
| JAX jit (rolling hyperplane JVP) | 3.236 | 7.555 | 0.182 | 0.333 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.468 | 1.581 | 0.570 | 0.678 |
| JAX jit (rolling hyperplanes) | 3.093 | 4.094 | 0.216 | 0.365 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.804 | 1.544 | 0.528 | 0.648 |
| Parakeet (Arrow input) | 4.938 | 10.677 | 0.237 | 0.240 |
| pandas Categorical | — | 0.099 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.085 | 2.211 | 0.201 | 0.185 |
| JAX jit (static dictionary) | 0.185 | 0.418 | 0.077 | 0.114 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.150 | 0.871 | 0.418 | 0.582 |
| JAX jit (packed gather) | 0.204 | 1.000 | 0.104 | 0.115 |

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
| Parakeet | 0.343 | 3.991 | 2.145 | 0.281 |
| PyTorch matmul | 0.034 | 75.754 | 0.181 | 0.081 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.335 | 2.920 | 1.424 | 0.282 |
| PyTorch matmul | 0.048 | 7.502 | 0.001 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.398 | 1.292 | 1.991 | 0.258 |
| PyTorch matmul | 0.026 | 86.737 | 0.145 | 0.086 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.349 | 1.537 | 1.466 | 0.302 |
| PyTorch matmul | 0.050 | 11.043 | 0.001 | 0.011 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.981 | 11.143 | 0.006 | 0.470 |
| PyTorch eager | 0.483 | 12.251 | 0.001 | 0.005 |
| torch.compile | 0.467 | 0.507 | 1.638 | 2.379 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 24.187 | 84.591 | 9.825 | 10.938 |
| PyTorch eager | 5.067 | 50.449 | 0.006 | 0.226 |
| torch.compile | 2.143 | 15.158 | 4.248 | 5.841 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.377 | 3.970 | 2.329 | 0.917 |
| PyTorch eager | 0.069 | 0.520 | 0.096 | 0.039 |
| torch.compile | 0.098 | 0.281 | 3.178 | 6.333 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.441 | 2.268 | 2.949 | 0.962 |
| xarray with CuPy | 0.537 | — | 0.262 | — |
| xarray with NumPy | — | 3.890 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 5.477 | 2.269 | 0.591 | 2.033 |
| xarray with CuPy | 0.797 | — | 0.127 | — |
| xarray with NumPy | — | 9.867 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.226 | 2.622 | 0.416 | 0.359 |
| CuPy sparse | 0.509 | — | 9.172 | — |
| SciPy sparse | — | 7.957 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.352 | 1.675 | 0.449 | 0.395 |
| CuPy | 1.490 | — | 5.943 | — |
| Parakeet (Arrow batch to result) | 1.664 | 2.964 | 0.003 | 0.002 |
| NumPy | — | 0.635 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.041 | 17.215 | 3.433 | 1.120 |
| CuPy | 0.835 | — | 1.113 | — |
| NumPy | — | 4.016 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.741 | 0.772 | 1.490 | 1.213 |
| CuPy | 0.744 | — | 1.819 | — |
| NumPy | — | 10.651 | — | 0.010 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.367 | 0.971 | 0.564 | 0.628 |
| CuPy | 0.408 | — | 1.083 | — |
| NumPy | — | 0.791 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.180 | 0.979 | 1.228 | 0.566 |
| CuPy | 0.250 | — | 0.286 | — |
| NumPy | — | 0.886 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.388 | 1.900 | 0.756 | 0.914 |
| CuPy | 0.712 | — | 0.094 | — |
| NumPy | — | 1.553 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.159 | 0.583 | 0.885 | 0.304 |
| CuPy | 0.106 | — | 0.260 | — |
| NumPy | — | 0.460 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.280 | 0.236 | 0.212 | 0.206 |
| RDKit bulk (CPU) | 0.029 | 0.035 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.773 | 10.601 | 0.009 | 0.011 |
| RDKit parse and bulk (CPU) | 5.246 | 6.775 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.2/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.178 | 1.060 | 0.550 | 0.788 |
| JAX ragged_dot | 0.296 | 6.014 | 2.992 | 0.228 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.163 | 0.376 | 0.225 | 0.248 |
| CuPy | 0.368 | — | 0.631 | — |
| NumPy | — | 1.947 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.148 | 0.343 | 0.202 | 0.206 |
| CuPy | 0.218 | — | 0.181 | — |
| NumPy | — | 1.043 | — | 0.001 |

<!-- end measurements -->
