# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.6 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.6) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.768 | 462.129 | 1.296 | 1.440 |
| Parakeet (comprehension) | 30.172 | 434.847 | 0.350 | 0.822 |
| Parakeet (par.* combinators) | 31.502 | 358.857 | 0.941 | 0.797 |
| Parakeet (par.map) | 29.610 | 421.755 | 0.354 | 0.804 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.341 | — | 0.297 | — |
| torch.compile | 17.703 | — | 7.363 | — |
| torch.compile (broadcast) | 73.494 | — | 7.083 | — |
| JAX jit | 130.421 | — | 0.420 | — |
| JAX jit (blocked GEMM) | 24.608 | 916.864 | 2.777 | 0.887 |
| Faiss (IndexFlatL2) | 18.328 | 806.099 | 0.121 | 0.870 |
| PyKeOps | 42.697 | 1,236.456 | 0.207 | 7.731 |
| Numba (parallel) | — | 1,640.551 | — | 3.008 |
| SciPy (cKDTree) | — | 2,834.075 | — | 3.070 |
| scikit-learn (brute) | — | 10,454.082 | — | 10.570 |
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
| Parakeet (NumPy style) · untiled | 7.487 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.507 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.510 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.554 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.452 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.684 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.520 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.610 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.100 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.878 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.299 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.813 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.279 | 1,881.972 | 2.233 | 2.386 |
| Parakeet (par.nn helpers) | 68.222 | 1,873.690 | 0.381 | 2.193 |
| Parakeet (comprehension) | 68.349 | 1,809.332 | 1.150 | 2.156 |
| Parakeet (par.* combinators) | 68.250 | 1,809.175 | 0.387 | 2.108 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.639 | — | 0.092 | — |
| torch.compile | 34.586 | — | 4.688 | — |
| torch.compile (broadcast) | 90.732 | — | 3.916 | — |
| JAX jit | 148.626 | — | 6.418 | — |
| JAX jit (blocked GEMM) | 48.857 | 5,005.813 | 1.813 | 5.611 |
| PyKeOps | 46.518 | 2,471.747 | 0.161 | 8.874 |
| Numba (parallel) | — | 2,392.211 | — | 4.331 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.380 | 451.878 | 3.331 | 0.936 |
| Parakeet (par.nn helpers) | 20.115 | 425.013 | 0.306 | 0.884 |
| Parakeet (par.* combinators) | 17.688 | 425.272 | 3.231 | 1.006 |
| CuPy | 122.956 | — | 6.289 | — |
| PyTorch SDPA | 12.683 | 104,852.431 | 0.104 | 105.193 |
| torch.compile | 12.828 | — | 0.142 | — |
| JAX jit | 22.472 | — | 3.509 | — |
| JAX jit (causal SDPA) | 22.613 | 2,154.858 | 0.687 | 2.157 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.701 | 13.393 | 0.517 | 0.316 |
| Parakeet (comprehension) | 13.403 | 16.711 | 0.443 | 0.315 |
| Parakeet (NumPy broadcast) | 13.404 | 19.609 | 0.340 | 0.313 |
| Parakeet (for loop) | 13.400 | 20.124 | 0.395 | 0.311 |
| CuPy | 26.366 | — | 1.132 | — |
| PyTorch (scatter_add) | 26.371 | 64.512 | 0.115 | 0.066 |
| torch.compile | 13.264 | — | 1.324 | — |
| JAX jit | 13.170 | — | 0.201 | — |
| JAX jit (segment sum) | 25.456 | 66.042 | 0.189 | 0.154 |
| Numba (parallel) | — | 8.332 | — | 2.808 |
| Numba (serial) | — | 41.973 | — | 0.404 |
| NumPy | — | 112.398 | — | 0.112 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 117.737 | Not run on this backend | 1.761 | — |
| Parakeet (BFS->DFS, CUDA) | 125.906 | Not run on this backend | 1.497 | — |
| XGBoost (CUDA hist, 1 tree) | 8.212 | — | 0.088 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.164 | — | 0.950 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.734 | — | 1.066 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 23.709 | — | 0.926 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.802 | — | 1.268 |
| scikit-learn (HistGB) | — | 68.988 | — | 0.093 |
| LightGBM (1 tree) | — | 4.585 | — | 0.034 |
| XGBoost (hist, 1 tree) | — | 2.990 | — | 0.014 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 74.121 | Not run on this backend | 0.078 | — |
| Parakeet (BFS->DFS, CUDA) | 82.173 | Not run on this backend | 0.086 | — |
| XGBoost (CUDA hist, 1 tree) | 9.348 | — | 0.010 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.402 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.242 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.013 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.851 | — | 0.006 |
| scikit-learn (HistGB) | — | 54.869 | — | 0.066 |
| LightGBM (1 tree) | — | 5.877 | — | 0.026 |
| XGBoost (hist, 1 tree) | — | 3.570 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.610 | 2,301.011 | 2.680 | 3.050 |
| Parakeet (par.nn helpers) | 37.616 | 2,456.669 | 0.272 | 2.412 |
| Parakeet (par.* combinators) | 37.345 | 2,536.890 | 0.694 | 2.710 |
| CuPy | 74.941 | — | 0.739 | — |
| PyTorch (cross_entropy) | 19.722 | 871.837 | 0.026 | 1.096 |
| torch.compile | 12.408 | — | 2.437 | — |
| JAX jit | 16.211 | — | 4.743 | — |
| JAX jit (blocked logsumexp) | 21.417 | 1,832.651 | 0.936 | 1.814 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.751 | 35.518 | 0.584 | 0.247 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.603 | 34.639 | 12.055 | 7.348 | 4.8e-08 | 9.2e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.518 | 32.106 | 5.835 | 6.881 | 8.7e-08 | 9e-08 | 98 |
| Parakeet NumPy functional TF32 | 2.366 | Not run on this backend | 8.574 | — | 7.3e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 2.367 | Not run on this backend | 5.590 | — | 7.2e-05 | — | 98 |
| torch.compile FP32 | 3.892 | 17.018 | 16.191 | 24.360 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 3.899 | — | 5.994 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.018 | — | 10.114 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 3.136 | 32.467 | 20.477 | 1.242 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.551 | — | 6.840 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 19.754 | 205.460 | 0.043 | 0.526 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.202 | 608.988 | 10.561 | 14.870 | 2.1e-07 | 1.9e-07 | 202 |
| Parakeet par.nn.Module FP32 | 12.561 | 484.025 | 7.846 | 13.339 | 2.1e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.959 | Not run on this backend | 8.037 | — | 7.8e-05 | — | 202 |
| Parakeet par.nn.Module TF32 | 6.933 | Not run on this backend | 5.437 | — | 7.8e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.338 | 258.844 | 13.202 | 13.018 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.566 | — | 9.798 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 6.582 | — | 10.292 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.978 | 243.051 | 33.411 | 1.211 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.356 | — | 8.822 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.046 | 1,282.321 | 0.075 | 1.516 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 58.269 | 2,293.706 | 11.180 | 25.687 | 1.7e-07 | 1.2e-07 | 295 |
| Parakeet par.nn.Module FP32 | 54.892 | 1,985.300 | 10.686 | 26.073 | 1.7e-07 | 1.2e-07 | 268 |
| Parakeet NumPy functional TF32 | 25.478 | Not run on this backend | 7.504 | — | 8.2e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 22.591 | Not run on this backend | 6.930 | — | 8.2e-05 (5 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.094 | 941.016 | 16.880 | 17.444 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.605 | — | 14.030 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 16.019 | — | 12.374 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.166 | 1,095.928 | 35.389 | 2.347 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 21.198 | — | 9.691 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.6/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.554 | 0.763 |
| Parakeet TF32 PTX | 6.315 | 20.155 |
| Parakeet TF32 NVRTC | 6.387 | 15.893 |
| Parakeet TF32 nvcc | 7.493 | 15.281 |
| torch.compile FP32 | 10.149 | 2.192 |
| torch.compile TF32 | 6.318 | 0.854 |
| torch.compile SDPA TF32 | 6.372 | 0.773 |
| JAX jit FP32 | 13.549 | 31.484 |
| JAX jit TF32 | 5.925 | 8.526 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.983 | 1,287.142 | 0.650 | 3.067 |
| Parakeet (2D comprehension) | 24.524 | 1,162.876 | 0.350 | 1.324 |
| PyTorch (CUDA eager) | 301.582 | — | 0.370 | — |
| PyTorch (CUDA torch.compile) | 18.508 | — | 105.275 | — |
| JAX (CUDA jit) | 28.842 | — | 6.385 | — |
| Numba (parallel) | — | 1,082.275 | — | 1.958 |
| PyTorch (shifted stencil) | — | 15,214.299 | — | 14.589 |
| JAX (jit shifted stencil) | — | 2,255.890 | — | 3.069 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.498 | 859.835 | 2.622 | 1.556 |
| Parakeet (online parfor, O(N) mem) | 853.476 | 1,104.261 | 1.352 | 1.631 |
| PyTorch (CUDA eager) | 46.376 | — | 0.283 | — |
| PyTorch (CUDA torch.compile) | 16.107 | — | 31.932 | — |
| JAX (CUDA jit) | 12.664 | — | 4.220 | — |
| SciPy (cdist + logsumexp) | — | 23,387.742 | — | 21.958 |
| Numba (parallel online) | — | 1,067.345 | — | 3.067 |
| PyTorch (cdist + logsumexp) | — | 2,678.719 | — | 2.648 |
| JAX (jit + logsumexp) | — | 1,975.339 | — | 1.646 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.780 | 636.569 | 0.334 | 0.817 |
| Parakeet (NumPy vectorized) | 10.459 | 663.098 | 0.656 | 1.106 |
| PyTorch (CUDA eager) | 903.718 | — | 0.875 | — |
| JAX (CUDA jit) | 35.074 | — | 0.231 | — |
| NumPy (vectorized RK4) | — | 29,618.284 | — | 29.504 |
| Numba (parallel) | — | 686.752 | — | 1.242 |
| PyTorch (vectorized RK4) | — | 11,694.733 | — | 9.070 |
| JAX (jit + fori_loop) | — | 4,826.349 | — | 5.220 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 816.037 | 911.327 | 1.553 | 1.321 |
| Parakeet (par.value_and_grad) | 68.230 | 2,051.557 | 0.917 | 2.409 |
| Parakeet (closed-form grad) | 68.441 | 2,030.413 | 0.754 | 2.400 |
| PyTorch (CUDA autograd) | 35.214 | — | 0.171 | — |
| JAX (CUDA jit + value_and_grad) | 32.063 | — | 0.505 | — |
| NumPy (vectorized GD) | — | 1,957.339 | — | 1.850 |
| Numba (parallel) | — | 124.708 | — | 1.529 |
| PyTorch (autograd GD) | — | 7,383.020 | — | 7.708 |
| JAX (jit + value_and_grad) | — | 4,664.472 | — | 4.471 |
| scikit-learn (L-BFGS solver) | — | 643.994 | — | 0.612 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.372 | 18.063 | 0.372 | 0.704 |
| JAX (sorted segment sum) | 7.095 | — | 0.222 | — |
| Parakeet (comprehension) | Not run on this backend | 15.447 | — | 0.277 |
| Parakeet (loop, 1T) | Not run on this backend | 18.572 | — | 0.320 |
| SciPy (scipy.sparse CSR) | — | 53.346 | — | 0.055 |
| Numba (parallel) | — | 15.055 | — | 1.041 |
| PyTorch (sparse CSR mm) | — | 18.804 | — | 0.059 |
| JAX (jit segment_sum) | — | 160.465 | — | 0.434 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.477 | 1.625 | 0.415 | 0.298 |
| JAX (batched anti-diagonals) | 5.029 | — | 0.205 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.424 | — | 0.271 |
| Numba (parallel) | — | 0.895 | — | 1.079 |
| NumPy (anti-diagonal batched) | — | 1,009.024 | — | 1.009 |
| PyTorch (anti-diagonal batched) | — | 153.477 | — | 0.170 |
| JAX (vmap + lax.scan) | — | 55.778 | — | 0.404 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.248 | 2.333 | 0.472 | 0.292 |
| JAX (jit + lax.scan) | 3.223 | 34.972 | 0.163 | 0.232 |
| NumPy (batched vectorized) | — | 378.040 | — | 0.395 |
| Numba (parallel) | — | 2.588 | — | 1.690 |
| PyTorch (batched vectorized) | — | 52.377 | — | 0.060 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.261 | 3.747 | 0.538 | 2.128 |
| Parakeet (par.map) | 0.256 | Not run on this backend | 0.305 | — |
| Parakeet (comprehension) | 0.254 | 3.969 | 0.289 | 0.213 |
| PyTorch (torch.compile) | 0.146 | — | 3.232 | — |
| PyTorch (eager) | 0.669 | — | 0.073 | — |
| JAX (jit) | 0.399 | — | 0.209 | — |
| Parakeet (par operators) | Not run on this backend | 3.694 | — | 0.230 |
| Parakeet (loop, 1T) | Not run on this backend | 3.743 | — | 0.215 |
| NumPy (broadcast) | — | 112.461 | — | 0.136 |
| Numba (parallel) | — | 2.112 | — | 0.990 |
| Numba (1T) | — | 90.751 | — | 0.344 |
| PyTorch (CPU) | — | 1,061.706 | — | 1.147 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.191 | Not run on this backend | 0.262 | — |
| Parakeet (comprehension) | 0.186 | 3.498 | 0.282 | 0.193 |
| JAX (jit) | 4.368 | — | 0.134 | — |
| Parakeet (par operators) | Not run on this backend | 3.597 | — | 0.208 |
| Parakeet (loop, 1T) | Not run on this backend | 90.783 | — | 0.258 |
| NumPy (vectorized) | — | 1,067.163 | — | 0.764 |
| Numba (parallel) | — | 6.329 | — | 0.637 |
| Numba (1T) | — | 86.374 | — | 0.296 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.416 | Not run on this backend | 0.525 | — |
| Parakeet (NumPy) | 0.416 | 1.005 | 0.510 | 0.228 |
| Parakeet (comprehension) | 0.415 | 1.123 | 0.523 | 0.241 |
| PyTorch (torch.compile) | 0.502 | — | 1.396 | — |
| JAX (jit) | 0.550 | — | 1.770 | — |
| Parakeet (par operators) | Not run on this backend | 1.177 | — | 0.237 |
| Parakeet (loop, 1T) | Not run on this backend | 19.415 | — | 0.310 |
| NumPy (broadcast) | — | 1,010.061 | — | 1.006 |
| Numba (parallel) | — | 1.927 | — | 0.533 |
| PyTorch (broadcast) | — | 304.391 | — | 0.309 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.516 | 8.829 | 0.413 | 0.346 |
| Parakeet (par.parfor) | 0.517 | Not run on this backend | 0.332 | — |
| Parakeet (comprehension) | 0.703 | 16.770 | 0.469 | 0.350 |
| PyTorch (torch.compile) | 0.334 | — | 5.117 | — |
| JAX (jit) | 2.187 | — | 0.112 | — |
| Parakeet (par operators) | Not run on this backend | 11.100 | — | 0.305 |
| Parakeet (loop, 1T) | Not run on this backend | 16.489 | — | 0.270 |
| NumPy (slicing) | — | 24.088 | — | 0.026 |
| Numba (parallel) | — | 1.711 | — | 0.502 |
| PyTorch (conv2d) | — | 42.226 | — | 0.062 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.340 | Not run on this backend | 0.477 | — |
| JAX (associative_scan) | 0.882 | — | 1.689 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.131 | — | 0.247 |
| Parakeet (SciPy lfilter) | Not run on this backend | 16.198 | — | 0.503 |
| Parakeet (1T) | Not run on this backend | 32.013 | — | 0.210 |
| SciPy (lfilter) | — | 67.067 | — | 0.065 |
| Numba (1T) | — | 25.636 | — | 0.153 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.522 | 12.525 | 0.904 | 0.522 |
| Parakeet (comprehension) | 1.515 | 13.045 | 0.822 | 0.512 |
| PyTorch (torch.compile) | 0.478 | — | 2.502 | — |
| JAX (jit) | 0.967 | — | 0.519 | — |
| Parakeet (loop, 1T) | Not run on this backend | 85.287 | — | 0.403 |
| NumPy (matmul + add.at) | — | 130.910 | — | 0.132 |
| Numba (parallel) | — | 9.194 | — | 3.151 |
| PyTorch (cdist + scatter) | — | 246.702 | — | 0.249 |
| scikit-learn (KMeans, 1 iter) | — | 53.181 | — | 0.092 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.6/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.453 | Not run on this backend | 0.615 | — |
| Parakeet (Biotite sequences to score) | 16.236 | 3.834 | 0.869 | 0.537 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.824 | — | 0.353 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.281 | — | 0.546 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.311 | — | 0.512 |
| Biopython (C PairwiseAligner) | — | 15.555 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.750 | — | 0.026 |
| parasail (C SIMD) | — | 12.817 | — | 0.013 |
| Numba (parallel) | — | 0.435 | — | 1.298 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.950 | Not run on this backend | 0.914 | — |
| Parakeet (list[str] to result) | 4.792 | 1.962 | 0.712 | 0.330 |
| Parakeet (pandas Arrow strings to result) | 4.612 | 1.355 | 0.398 | 0.338 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.623 | — | 0.743 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.855 | — | 0.283 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.492 | — | 0.267 |
| edlib (C++ Myers) | — | 7.974 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.014 | — | 0.005 |
| Numba (parallel) | — | 0.197 | — | 2.469 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.328 | Not run on this backend | 1.780 | — |
| PyTorch (torch.compile float32) | 0.782 | — | 3.012 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 31.083 | — | 2.063 |
| Parakeet (tiled, 1T) | Not run on this backend | 56.573 | — | 0.463 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.888 | — | 0.236 |
| RDKit (C++ BulkTanimoto) | — | 371.316 | — | 0.367 |
| Numba (parallel) | — | 1.823 | — | 0.825 |
| SciPy (cdist jaccard) | — | 7,987.478 | — | 8.057 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.938 | Not run on this backend | 5.055 | — |
| Parakeet (comprehension) | 1.051 | Not run on this backend | 5.356 | — |
| Parakeet (Biotite atoms to result) | 1.751 | Not run on this backend | 5.303 | — |
| PyTorch (batched SVD) | 1.933 | 7.074 | 0.959 | 0.032 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.958 | — | 2.989 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.967 | — | 2.720 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.941 | — | 2.125 |
| NumPy (batched SVD) | — | 26.810 | — | 0.028 |
| Biotite (batched f32) | — | 28.013 | — | 0.035 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.362 | — | 3.011 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.425 | Not run on this backend | 0.317 | — |
| PyTorch (scatter_add) | 0.917 | — | 0.030 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 28.674 | — | 0.339 |
| Parakeet (scatter, 1T) | Not run on this backend | 31.918 | — | 0.232 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.712 | — | 0.226 |
| NumPy (6× bincount) | — | 34.337 | — | 0.043 |
| Numba (1T) | — | 8.129 | — | 0.288 |
| Numba (parallel) | — | 87.924 | — | 3.536 |
| PyTorch (scatter) | — | 32.156 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.205 | 2.204 | 0.704 | 0.439 |
| Parakeet (par.parfor) | 0.193 | 1.262 | 0.425 | 0.332 |
| Parakeet (NumPy) | 0.388 | 7.201 | 1.625 | 1.365 |
| Parakeet (Biotite atoms to result) | 1.650 | Not run on this backend | 4.855 | — |
| PyTorch (torch.compile) | 0.115 | — | 2.105 | — |
| JAX (jit) | 0.324 | — | 0.467 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.552 | — | 0.498 |
| NumPy (broadcast) | — | 36.347 | — | 0.042 |
| Biotite (dihedral) | — | 45.718 | — | 0.046 |
| Numba (parallel) | — | 0.408 | — | 1.022 |
| PyTorch (vectorized) | — | 14.875 | — | 0.032 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.187 | — | 4.996 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.939 | Not run on this backend | 0.485 | — |
| Parakeet (filter_pairs) | 3.496 | Not run on this backend | 0.570 | — |
| Parakeet (Biotite atoms to result) | 5.695 | 3.889 | 0.435 | 0.343 |
| PyTorch (cdist + nonzero) | 0.920 | — | 0.048 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.832 | — | 0.918 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.086 | — | 0.317 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.836 | — | 0.311 |
| Parakeet (loop, 1T) | Not run on this backend | 19.470 | — | 0.297 |
| SciPy (cKDTree.query_pairs) | — | 5.936 | — | 0.007 |
| Biotite (CellList) | — | 8.140 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.691 | — | 1.407 |
| SciPy (cdist full matrix) | — | 118.620 | — | 0.123 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 89.845 | 168.789 | 0.751 | 0.634 |
| Parakeet (FASTQ text pairs to result) | 169.172 | 206.817 | 1.105 | 0.650 |
| Parakeet (read comprehension) | Not run on this backend | 172.858 | — | 0.741 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 243.107 | — | 0.678 |
| Numba (parallel rolling) | — | 543.092 | — | 4.414 |
| Biotite (KmerAlphabet) | — | 5,931.158 | — | 9.976 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.921 | Not run on this backend | 1.022 | — |
| Parakeet (list[str] to result) | 7.719 | 4.692 | 0.300 | 0.246 |
| Parakeet (packed, multicore) | Not run on this backend | 1.088 | — | 0.699 |
| Parakeet (packed, 1T) | Not run on this backend | 10.004 | — | 0.596 |
| Numba (same unitig scoring, parallel) | — | 0.360 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 17.245 | Not run on this backend | 1.048 | — |
| Parakeet (list[str] to abundance) | 67.225 | 56.438 | 1.569 | 0.892 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.644 | — | 0.749 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 139.172 | — | 0.727 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 73.889 | — | 0.684 |
| Numba (parallel EC + EM) | — | 10.878 | — | 5.038 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.447 | 4.200 | 2.581 | 1.132 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.301 | — | 1.858 |
| Parakeet (1T) | Not run on this backend | 24.912 | — | 0.031 |
| Numba (parallel, 32T) | — | 11.489 | — | 13.094 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,104.367 | — | 2.125 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.327 | 1.688 | 0.908 | 0.757 |
| Parakeet (pandas, dense keys) | 1.342 | 2.006 | 0.524 | 0.936 |
| Parakeet (SeriesGroupBy .agg) | 1.342 | 2.326 | 0.353 | 0.577 |
| Parakeet (pandas, dynamic keys) | 11.350 | 21.807 | 1.067 | 1.094 |
| Parakeet (direct pd.DataFrame) | 11.902 | 17.317 | 0.701 | 1.105 |
| pandas (eager) | — | 25.666 | — | 0.042 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 25.725 | 19.087 | 1.255 | 1.398 |
| Parakeet (direct pd.DataFrame) | 26.109 | 35.776 | 0.973 | 1.448 |
| pandas (eager) | — | 42.440 | — | 0.040 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 46.668 | 21.662 | 0.750 | 1.158 |
| Parakeet (direct pd.DataFrame) | 37.503 | 23.624 | 0.658 | 0.770 |
| pandas (eager) | — | 8.417 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.067 | 1.742 | 0.371 | 0.344 |
| Parakeet (direct pd.DataFrame) | 2.434 | 2.855 | 0.280 | 0.285 |
| pandas (eager) | — | 5.002 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.990 | 1.934 | 0.398 | 0.541 |
| Parakeet (direct pd.Series) | 9.445 | 2.099 | 0.265 | 0.289 |
| pandas (eager) | — | 21.329 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.993 | 5.463 | 0.731 | 0.544 |
| Parakeet (direct pd.Series) | 13.796 | 5.815 | 0.447 | 0.378 |
| pandas (eager) | — | 40.950 | — | 0.031 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.271 | 1.664 | 0.456 | 0.533 |
| Parakeet (direct pd.Series Arrow) | 1.554 | 1.938 | 0.263 | 0.295 |
| pandas (eager, object str) | — | 18.119 | — | 0.026 |
| pandas (eager, pyarrow str) | — | 18.459 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.967 | 10.353 | 0.931 | 0.617 |
| Parakeet (direct pd.Series Float64) | 13.576 | 12.204 | 0.385 | 0.408 |
| pandas (eager) | — | 27.622 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.295 | 2.499 | 0.310 | 0.346 |
| Parakeet (direct pd.DataFrame) | 1.832 | 3.446 | 0.232 | 0.309 |
| pandas (eager) | — | 21.179 | — | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.509 | 0.317 | 0.245 | 0.230 |
| Python class + NumPy (eager) | — | 1.351 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.596 | 2.113 | 0.228 | 0.175 |
| Parakeet (Alphabet LUT) | 1.671 | 0.874 | 0.208 | 0.176 |
| Parakeet (loop) | 1.196 | Not run on this backend | 0.222 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.455 | — | 0.217 |
| NumPy (broadcast) | — | 5.807 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 19.300 | 1.557 | 1.409 | 1.323 |
| pandas (eager) | — | 0.387 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.206 | 0.935 | 0.286 | 0.255 |
| pandas (eager) | — | 0.959 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.648 | 1.951 | 0.323 | 0.318 |
| pandas (eager) | — | 4.318 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.057 | 2.088 | 0.370 | 0.435 |
| pandas (eager) | — | 5.790 | — | 0.010 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.433 | 0.779 |
| Parakeet (comprehension) | 0.443 | 0.399 |
| Parakeet (par.* combinators) | 0.396 | 0.409 |
| Parakeet (par.map) | 0.375 | 0.388 |
| Parakeet (for loop) | 0.386 | 0.392 |
| Numba (parallel) | 0.046 | 1.092 |
| Faiss (IndexFlatL2) | 0.072 | 0.004 |
| SciPy (cKDTree) | 8.612 | 0.010 |
| scikit-learn (brute) | 1.157 | 0.019 |
| PyKeOps | 0.076 | 6.314 |
| PyTorch (cdist) | 206.617 | 0.302 |
| NumPy | 10.312 | 0.015 |
| JAX jit (blocked GEMM) | 0.538 | 0.203 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.967 | 0.390 |
| Parakeet (par.nn helpers) | 0.964 | 0.254 |
| Parakeet (comprehension) | 0.938 | 0.291 |
| Parakeet (par.* combinators) | 0.894 | 0.250 |
| Parakeet (for loop) | 0.854 | 0.265 |
| Numba (parallel) | 0.105 | 1.849 |
| PyKeOps | 0.197 | 6.209 |
| SciPy (cdist) | 1.407 | 0.009 |
| PyTorch (cdist) | 226.447 | 0.239 |
| NumPy | 11.504 | 0.012 |
| JAX jit (blocked GEMM) | 1.323 | 0.101 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.388 | 0.003 |
| Parakeet (comprehension) | 1.314 | 0.002 |
| Parakeet (par.* combinators) | 1.238 | 0.002 |
| Parakeet (par.map) | 1.324 | 0.002 |
| Parakeet (for loop) | 1.167 | 0.002 |
| Numba (parallel) | 2.967 | 0.003 |
| Faiss (IndexFlatL2) | 1.165 | 0.010 |
| SciPy (cKDTree) | 12.965 | 0.015 |
| scikit-learn (brute) | 18.674 | 0.028 |
| PyKeOps | 2.205 | 0.005 |
| PyTorch (cdist) | 217.165 | 0.250 |
| NumPy | 254.336 | 0.255 |
| JAX jit (blocked GEMM) | 4.858 | 0.091 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.914 | 0.005 |
| Parakeet (par.nn helpers) | 3.944 | 0.005 |
| Parakeet (comprehension) | 3.967 | 0.005 |
| Parakeet (par.* combinators) | 3.891 | 0.005 |
| Parakeet (for loop) | 4.547 | 0.006 |
| Numba (parallel) | 4.115 | 0.005 |
| PyKeOps | 4.349 | 0.006 |
| SciPy (cdist) | 79.213 | 0.080 |
| PyTorch (cdist) | 220.017 | 0.253 |
| NumPy | 279.893 | 0.284 |
| JAX jit (blocked GEMM) | 11.830 | 0.121 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.819 | 0.425 |
| Parakeet (par.nn helpers) | 1.708 | 0.448 |
| Parakeet (par.* combinators) | 1.642 | 0.551 |
| PyTorch SDPA | 616.221 | 2.510 |
| NumPy | 7.458 | 0.020 |
| JAX jit (causal SDPA) | 3.003 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.425 | 0.317 |
| Parakeet (par.nn helpers) | 1.428 | 0.327 |
| Parakeet (par.* combinators) | 1.438 | 0.366 |
| PyTorch (cross_entropy) | 0.547 | 0.070 |
| NumPy | 3.935 | 0.005 |
| JAX jit (blocked logsumexp) | 3.602 | 0.162 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.501 | 0.312 |
| Parakeet (comprehension) | 0.545 | 0.315 |
| Parakeet (NumPy broadcast) | 0.568 | 0.310 |
| Parakeet (for loop) | 0.515 | 0.312 |
| Numba (parallel) | 0.107 | 2.724 |
| Numba (serial) | 0.288 | 0.406 |
| PyTorch (scatter_add) | 0.497 | 0.001 |
| NumPy | 0.700 | 0.001 |
| JAX jit (segment sum) | 0.804 | 0.102 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.6 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`06bfe851649b`](https://github.com/iskandr/parakeet/commit/06bfe851649bc23fae02c0a03caae8fcbae77794).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.6/benchmarks)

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
| Parakeet (planned) | 0.165 | 0.587 | 0.874 | 0.572 |
| Parakeet (source order) | 0.159 | 0.468 | 0.342 | 0.180 |
| JAX jit (factored) | 0.327 | 0.816 | 0.246 | 0.128 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.112 | 0.701 | 0.604 | 0.213 |
| Parakeet (source order) | 0.853 | 0.296 | 0.477 | 0.176 |
| JAX jit (factored) | 0.358 | 0.211 | 0.223 | 0.089 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.120 | 0.496 | 0.662 | 0.251 |
| Parakeet (source order) | 0.929 | 0.976 | 0.571 | 0.228 |
| JAX jit (factored) | 0.265 | 0.701 | 0.152 | 0.078 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.235 | 1.126 | 1.238 | 0.209 |
| Parakeet (separate projections) | 0.240 | 1.062 | 1.663 | 0.207 |
| JAX jit (factored) | 0.618 | 2.828 | 5.180 | 0.066 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.120 | Not run on this backend | 0.242 | — |
| Parakeet (NVRTC) | 0.122 | Not run on this backend | 0.107 | — |
| JAX jit | 0.317 | 0.906 | 0.096 | 0.016 |
| Parakeet (CPU) | Not run on this backend | 0.151 | — | 0.252 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.348 | 3.556 | 0.946 | 0.835 |
| JAX jit (sorted segment reductions) | 0.580 | 6.182 | 0.481 | 0.476 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.474 | 2.455 | 0.414 | 0.291 |
| JAX jit (rolling hyperplane JVP) | 3.303 | 8.026 | 0.245 | 0.323 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.537 | 1.913 | 0.694 | 0.735 |
| JAX jit (rolling hyperplanes) | 3.650 | 3.960 | 0.286 | 0.350 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.784 | 1.597 | 0.558 | 0.621 |
| Parakeet (Arrow input) | 4.686 | 9.888 | 0.338 | 0.231 |
| pandas Categorical | — | 0.066 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.108 | 2.177 | 0.244 | 0.193 |
| JAX jit (static dictionary) | 0.400 | 0.318 | 0.107 | 0.106 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.186 | 0.749 | 0.482 | 0.570 |
| JAX jit (packed gather) | 0.283 | 0.745 | 0.125 | 0.114 |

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
| Parakeet | 0.396 | 3.813 | 2.373 | 0.276 |
| PyTorch matmul | 0.042 | 75.124 | 0.226 | 0.076 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.404 | 2.263 | 1.504 | 0.263 |
| PyTorch matmul | 0.070 | 7.305 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.405 | 0.955 | 2.376 | 0.253 |
| PyTorch matmul | 0.035 | 71.614 | 0.167 | 0.075 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.407 | 1.065 | 1.539 | 0.257 |
| PyTorch matmul | 0.071 | 8.967 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.284 | 10.188 | 0.021 | 0.448 |
| PyTorch eager | 0.484 | 11.262 | 0.001 | 0.005 |
| torch.compile | 0.464 | 0.489 | 1.721 | 2.214 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 15.284 | 194.024 | 12.426 | 9.903 |
| PyTorch eager | 6.025 | 47.570 | 0.007 | 0.049 |
| torch.compile | 2.540 | 21.695 | 7.910 | 5.196 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.437 | 1.510 | 2.986 | 0.934 |
| PyTorch eager | 0.068 | 0.896 | 0.115 | 0.071 |
| torch.compile | 0.125 | 0.262 | 3.918 | 6.196 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.465 | 2.082 | 3.256 | 0.857 |
| xarray with CuPy | 0.599 | — | 0.299 | — |
| xarray with NumPy | — | 3.538 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.797 | 2.341 | 0.686 | 1.919 |
| xarray with CuPy | 0.839 | — | 0.144 | — |
| xarray with NumPy | — | 9.533 | — | 0.033 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.247 | 3.293 | 0.470 | 0.383 |
| CuPy sparse | 0.642 | — | 10.799 | — |
| SciPy sparse | — | 7.655 | — | 0.014 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.386 | 1.847 | 0.521 | 0.393 |
| CuPy | 1.930 | — | 7.272 | — |
| Parakeet (Arrow batch to result) | 1.866 | 2.912 | 0.004 | 0.003 |
| NumPy | — | 0.631 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 15.966 | 17.918 | 3.796 | 1.092 |
| CuPy | 0.975 | — | 1.333 | — |
| NumPy | — | 3.897 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.162 | 0.866 | 1.749 | 1.098 |
| CuPy | 0.940 | — | 2.117 | — |
| NumPy | — | 10.287 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 1.137 | 0.657 | 0.627 |
| CuPy | 0.552 | — | 1.262 | — |
| NumPy | — | 1.125 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.708 | 1.602 | 0.543 |
| CuPy | 0.429 | — | 0.346 | — |
| NumPy | — | 0.561 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.401 | 1.781 | 0.918 | 0.837 |
| CuPy | 0.948 | — | 0.109 | — |
| NumPy | — | 1.328 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.205 | 0.548 | 1.024 | 0.284 |
| CuPy | 0.130 | — | 0.334 | — |
| NumPy | — | 0.504 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.288 | 0.316 | 0.249 | 0.195 |
| RDKit bulk (CPU) | 0.030 | 0.032 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.906 | 9.336 | 0.011 | 0.010 |
| RDKit parse and bulk (CPU) | 5.725 | 5.704 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.6/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.200 | 0.829 | 0.646 | 0.683 |
| JAX ragged_dot | 0.397 | 5.358 | 3.693 | 0.157 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.189 | 0.423 | 0.263 | 0.230 |
| CuPy | 0.452 | — | 0.810 | — |
| NumPy | — | 1.750 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.196 | 0.543 | 0.244 | 0.207 |
| CuPy | 0.277 | — | 0.212 | — |
| NumPy | — | 1.058 | — | 0.002 |

<!-- end measurements -->
