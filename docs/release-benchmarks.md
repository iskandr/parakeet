# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.33 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.33) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.693 | 420.251 | 0.993 | 1.801 |
| Parakeet (comprehension) | 29.515 | 440.415 | 0.282 | 0.817 |
| Parakeet (par.* combinators) | 31.398 | 365.425 | 0.721 | 0.799 |
| Parakeet (par.map) | 29.496 | 424.637 | 0.281 | 0.805 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.249 | — | 0.243 | — |
| torch.compile | 17.293 | — | 5.156 | — |
| torch.compile (broadcast) | 73.884 | — | 6.780 | — |
| JAX jit | 130.267 | — | 0.334 | — |
| JAX jit (blocked GEMM) | 24.559 | 686.371 | 2.047 | 0.829 |
| Faiss (IndexFlatL2) | 18.297 | 1,294.147 | 0.088 | 1.679 |
| PyKeOps | 42.583 | 1,229.235 | 0.158 | 7.505 |
| Numba (parallel) | — | 1,626.477 | — | 2.777 |
| SciPy (cKDTree) | — | 2,778.866 | — | 3.152 |
| scikit-learn (brute) | — | 10,302.662 | — | 10.466 |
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
| Parakeet (NumPy style) · untiled | 8.860 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.386 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.941 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.440 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.060 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.472 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.124 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.505 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.641 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.837 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.303 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.846 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.209 | 2,460.918 | 1.860 | 2.865 |
| Parakeet (par.nn helpers) | 68.240 | 2,477.574 | 0.344 | 3.047 |
| Parakeet (comprehension) | 68.142 | 2,594.969 | 0.977 | 2.899 |
| Parakeet (par.* combinators) | 68.132 | 2,566.897 | 0.336 | 2.790 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.715 | — | 0.090 | — |
| torch.compile | 34.354 | — | 3.638 | — |
| torch.compile (broadcast) | 91.094 | — | 3.002 | — |
| JAX jit | 148.363 | — | 7.940 | — |
| JAX jit (blocked GEMM) | 49.166 | 4,409.431 | 1.310 | 5.274 |
| PyKeOps | 46.381 | 2,420.981 | 0.134 | 9.051 |
| Numba (parallel) | — | 2,405.715 | — | 4.508 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.853 | 544.772 | 2.739 | 1.340 |
| Parakeet (par.nn helpers) | 19.843 | 526.699 | 0.251 | 1.278 |
| Parakeet (par.* combinators) | 14.688 | 578.340 | 2.622 | 1.409 |
| CuPy | 122.814 | — | 4.198 | — |
| PyTorch SDPA | 12.475 | 123,816.651 | 0.054 | 127.090 |
| torch.compile | 12.504 | — | 0.106 | — |
| JAX jit | 22.486 | — | 3.111 | — |
| JAX jit (causal SDPA) | 22.536 | 2,007.836 | 0.512 | 2.033 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 14.003 | 26.500 | 0.403 | 0.361 |
| Parakeet (comprehension) | 13.401 | 28.954 | 0.346 | 0.362 |
| Parakeet (NumPy broadcast) | 13.340 | 29.369 | 0.262 | 0.358 |
| Parakeet (for loop) | 13.339 | 29.388 | 0.298 | 0.336 |
| CuPy | 26.328 | — | 0.821 | — |
| PyTorch (scatter_add) | 26.342 | 69.412 | 0.066 | 0.076 |
| torch.compile | 13.204 | — | 0.902 | — |
| JAX jit | 16.228 | — | 0.160 | — |
| JAX jit (segment sum) | 25.300 | 64.004 | 0.140 | 0.165 |
| Numba (parallel) | — | 13.441 | — | 3.131 |
| Numba (serial) | — | 48.410 | — | 0.435 |
| NumPy | — | 126.020 | — | 0.126 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.289 | Not run on this backend | 1.318 | — |
| Parakeet (BFS->DFS, CUDA) | 114.320 | Not run on this backend | 1.128 | — |
| XGBoost (CUDA hist, 1 tree) | 4.900 | — | 0.062 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 26.294 | — | 4.149 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 14.432 | — | 1.279 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 27.773 | — | 1.055 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 14.763 | — | 1.464 |
| scikit-learn (HistGB) | — | 75.062 | — | 0.115 |
| LightGBM (1 tree) | — | 5.292 | — | 0.042 |
| XGBoost (hist, 1 tree) | — | 3.931 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.106 | Not run on this backend | 0.072 | — |
| Parakeet (BFS->DFS, CUDA) | 71.711 | Not run on this backend | 0.074 | — |
| XGBoost (CUDA hist, 1 tree) | 4.941 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 10.305 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.888 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.940 | — | 0.012 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.000 | — | 0.007 |
| scikit-learn (HistGB) | — | 61.026 | — | 0.095 |
| LightGBM (1 tree) | — | 7.106 | — | 0.030 |
| XGBoost (hist, 1 tree) | — | 3.322 | — | 0.036 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.503 | 3,320.450 | 1.656 | 3.489 |
| Parakeet (par.nn helpers) | 37.508 | 3,253.851 | 0.234 | 3.624 |
| Parakeet (par.* combinators) | 37.331 | 2,687.336 | 0.534 | 3.109 |
| CuPy | 74.836 | — | 0.543 | — |
| PyTorch (cross_entropy) | 21.409 | 962.059 | 0.022 | 1.117 |
| torch.compile | 11.601 | — | 1.713 | — |
| JAX jit | 15.547 | — | 4.506 | — |
| JAX jit (blocked logsumexp) | 21.482 | 1,996.214 | 0.707 | 1.982 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.357 | 34.715 | 0.419 | 0.152 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.135 | 35.251 | 8.093 | 9.702 | 4.9e-08 | 1e-07 | 131 |
| Parakeet par.nn.Module FP32 | 2.145 | 29.929 | 4.365 | 7.780 | 4.4e-08 | 1.1e-07 | 110 |
| Parakeet NumPy functional TF32 | 2.270 | Not run on this backend | 9.822 | — | 7.5e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.076 | Not run on this backend | 6.010 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 2.427 | 75.787 | 11.097 | 25.715 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.517 | — | 3.905 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.580 | — | 6.983 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.797 | 33.022 | 14.481 | 1.452 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.104 | — | 5.059 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.006 | 230.910 | 0.023 | 0.566 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.390 | 391.812 | 8.009 | 13.218 | 1.5e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 12.728 | 324.047 | 5.363 | 11.720 | 1.6e-07 | 2.1e-07 | 191 |
| Parakeet NumPy functional TF32 | 6.091 | Not run on this backend | 7.655 | — | 7.9e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 5.907 | Not run on this backend | 5.869 | — | 7.9e-05 | — | 203 |
| torch.compile FP32 | 8.299 | 214.621 | 8.208 | 13.457 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.922 | — | 6.338 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.024 | — | 6.863 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.522 | 268.519 | 23.440 | 1.276 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.803 | — | 6.519 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.763 | 1,064.897 | 0.056 | 1.710 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 53.485 | 1,722.324 | 7.182 | 18.455 | 1.7e-07 | 1.2e-07 | 315 |
| Parakeet par.nn.Module FP32 | 54.235 | 1,441.151 | 7.610 | 18.095 | 1.7e-07 | 1.3e-07 | 290 |
| Parakeet NumPy functional TF32 | 19.012 | Not run on this backend | 8.957 | — | 8.1e-05 (4 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 21.385 | Not run on this backend | 6.773 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.023 | 860.943 | 11.287 | 17.548 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.203 | — | 9.180 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.861 | — | 8.111 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.023 | 1,085.986 | 24.012 | 2.362 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.351 | — | 7.323 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.33/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.721 | 0.440 |
| Parakeet TF32 PTX | 6.361 | 12.657 |
| Parakeet TF32 NVRTC | 6.256 | 11.362 |
| Parakeet TF32 nvcc | 6.581 | 11.295 |
| torch.compile FP32 | 10.004 | 1.407 |
| torch.compile TF32 | 3.736 | 0.503 |
| torch.compile SDPA TF32 | 3.998 | 0.483 |
| JAX jit FP32 | 11.168 | 22.303 |
| JAX jit TF32 | 5.306 | 6.582 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.132 | 2,202.358 | 0.513 | 5.124 |
| Parakeet (2D comprehension) | 24.059 | 2,082.404 | 0.286 | 2.373 |
| PyTorch (CUDA eager) | 301.863 | — | 0.390 | — |
| PyTorch (CUDA torch.compile) | 17.504 | — | 75.807 | — |
| JAX (CUDA jit) | 24.078 | — | 4.204 | — |
| Numba (parallel) | — | 1,129.900 | — | 1.976 |
| PyTorch (shifted stencil) | — | 22,268.983 | — | 18.478 |
| JAX (jit shifted stencil) | — | 2,556.419 | — | 3.159 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.371 | 1,321.053 | 1.963 | 2.234 |
| Parakeet (online parfor, O(N) mem) | 847.507 | 1,873.184 | 1.282 | 2.558 |
| PyTorch (CUDA eager) | 46.316 | — | 0.231 | — |
| PyTorch (CUDA torch.compile) | 16.326 | — | 18.511 | — |
| JAX (CUDA jit) | 12.191 | — | 4.181 | — |
| SciPy (cdist + logsumexp) | — | 23,099.145 | — | 23.243 |
| Numba (parallel online) | — | 1,076.742 | — | 3.058 |
| PyTorch (cdist + logsumexp) | — | 2,766.226 | — | 2.799 |
| JAX (jit + logsumexp) | — | 1,465.684 | — | 1.361 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.006 | 645.980 | 0.246 | 0.881 |
| Parakeet (NumPy vectorized) | 9.997 | 687.127 | 0.485 | 1.153 |
| PyTorch (CUDA eager) | 874.328 | — | 0.875 | — |
| JAX (CUDA jit) | 34.657 | — | 0.175 | — |
| NumPy (vectorized RK4) | — | 37,099.574 | — | 31.029 |
| Numba (parallel) | — | 650.262 | — | 1.417 |
| PyTorch (vectorized RK4) | — | 10,447.558 | — | 9.711 |
| JAX (jit + fori_loop) | — | 5,479.660 | — | 5.114 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.435 | 1,060.302 | 1.378 | 1.482 |
| Parakeet (par.value_and_grad) | 67.504 | 3,350.357 | 0.713 | 3.881 |
| Parakeet (closed-form grad) | 67.623 | 3,524.288 | 0.604 | 3.556 |
| PyTorch (CUDA autograd) | 35.163 | — | 0.115 | — |
| JAX (CUDA jit + value_and_grad) | 31.216 | — | 0.342 | — |
| NumPy (vectorized GD) | — | 3,009.569 | — | 2.792 |
| Numba (parallel) | — | 125.947 | — | 1.587 |
| PyTorch (autograd GD) | — | 6,051.809 | — | 5.608 |
| JAX (jit + value_and_grad) | — | 4,251.944 | — | 4.938 |
| scikit-learn (L-BFGS solver) | — | 767.851 | — | 0.661 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.164 | 21.330 | 0.286 | 0.817 |
| JAX (sorted segment sum) | 6.551 | — | 0.148 | — |
| Parakeet (comprehension) | Not run on this backend | 20.724 | — | 0.336 |
| Parakeet (loop, 1T) | Not run on this backend | 20.269 | — | 0.361 |
| SciPy (scipy.sparse CSR) | — | 60.285 | — | 0.057 |
| Numba (parallel) | — | 19.589 | — | 1.237 |
| PyTorch (sparse CSR mm) | — | 23.464 | — | 0.045 |
| JAX (jit segment_sum) | — | 180.293 | — | 0.443 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.112 | 1.918 | 0.319 | 0.299 |
| JAX (batched anti-diagonals) | 3.747 | — | 0.146 | — |
| Parakeet (loop, 1T) | Not run on this backend | 29.320 | — | 0.302 |
| Numba (parallel) | — | 0.913 | — | 1.220 |
| NumPy (anti-diagonal batched) | — | 1,106.890 | — | 1.142 |
| PyTorch (anti-diagonal batched) | — | 195.849 | — | 0.185 |
| JAX (vmap + lax.scan) | — | 63.085 | — | 0.448 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.405 | 2.354 | 0.354 | 0.312 |
| JAX (jit + lax.scan) | 3.661 | 37.334 | 0.127 | 0.279 |
| NumPy (batched vectorized) | — | 404.207 | — | 0.391 |
| Numba (parallel) | — | 2.680 | — | 2.154 |
| PyTorch (batched vectorized) | — | 101.358 | — | 0.089 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.146 | 4.197 | 0.414 | 2.152 |
| Parakeet (par.map) | 0.144 | Not run on this backend | 0.238 | — |
| Parakeet (comprehension) | 0.141 | 4.258 | 0.224 | 0.233 |
| PyTorch (torch.compile) | 0.126 | — | 2.251 | — |
| PyTorch (eager) | 0.660 | — | 0.048 | — |
| JAX (jit) | 0.300 | — | 0.143 | — |
| Parakeet (par operators) | Not run on this backend | 3.760 | — | 0.253 |
| Parakeet (loop, 1T) | Not run on this backend | 3.967 | — | 0.230 |
| NumPy (broadcast) | — | 125.138 | — | 0.155 |
| Numba (parallel) | — | 1.982 | — | 1.069 |
| Numba (1T) | — | 89.162 | — | 0.336 |
| PyTorch (CPU) | — | 1,185.387 | — | 1.475 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.152 | Not run on this backend | 0.195 | — |
| Parakeet (comprehension) | 0.149 | 3.796 | 0.230 | 0.199 |
| JAX (jit) | 4.190 | — | 0.098 | — |
| Parakeet (par operators) | Not run on this backend | 3.613 | — | 0.202 |
| Parakeet (loop, 1T) | Not run on this backend | 93.464 | — | 0.286 |
| NumPy (vectorized) | — | 1,063.763 | — | 0.768 |
| Numba (parallel) | — | 6.261 | — | 0.664 |
| Numba (1T) | — | 84.705 | — | 0.278 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.374 | Not run on this backend | 0.429 | — |
| Parakeet (NumPy) | 0.376 | 1.138 | 0.405 | 0.234 |
| Parakeet (comprehension) | 0.374 | 1.136 | 0.415 | 0.249 |
| PyTorch (torch.compile) | 0.476 | — | 0.972 | — |
| JAX (jit) | 0.440 | — | 1.565 | — |
| Parakeet (par operators) | Not run on this backend | 1.238 | — | 0.234 |
| Parakeet (loop, 1T) | Not run on this backend | 19.122 | — | 0.299 |
| NumPy (broadcast) | — | 999.383 | — | 0.987 |
| Numba (parallel) | — | 1.854 | — | 0.567 |
| PyTorch (broadcast) | — | 376.015 | — | 0.335 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.472 | 10.103 | 0.321 | 0.372 |
| Parakeet (par.parfor) | 0.448 | Not run on this backend | 0.258 | — |
| Parakeet (comprehension) | 0.628 | 18.594 | 0.362 | 0.393 |
| PyTorch (torch.compile) | 0.275 | — | 2.685 | — |
| JAX (jit) | 2.076 | — | 0.066 | — |
| Parakeet (par operators) | Not run on this backend | 12.504 | — | 0.321 |
| Parakeet (loop, 1T) | Not run on this backend | 18.152 | — | 0.317 |
| NumPy (slicing) | — | 25.019 | — | 0.028 |
| Numba (parallel) | — | 2.001 | — | 0.542 |
| PyTorch (conv2d) | — | 50.641 | — | 0.080 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.370 | Not run on this backend | 0.372 | — |
| JAX (associative_scan) | 0.815 | — | 1.276 | — |
| Parakeet (parallel scan) | Not run on this backend | 13.698 | — | 0.422 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.190 | — | 0.244 |
| Parakeet (1T) | Not run on this backend | 31.059 | — | 0.217 |
| SciPy (lfilter) | — | 65.885 | — | 0.066 |
| Numba (1T) | — | 23.772 | — | 0.163 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.437 | 14.249 | 0.761 | 0.566 |
| Parakeet (comprehension) | 1.707 | 13.852 | 0.638 | 0.547 |
| PyTorch (torch.compile) | 0.389 | — | 1.631 | — |
| JAX (jit) | 0.841 | — | 0.376 | — |
| Parakeet (loop, 1T) | Not run on this backend | 86.504 | — | 0.418 |
| NumPy (matmul + add.at) | — | 123.725 | — | 0.128 |
| Numba (parallel) | — | 8.957 | — | 3.192 |
| PyTorch (cdist + scatter) | — | 247.943 | — | 0.285 |
| scikit-learn (KMeans, 1 iter) | — | 57.730 | — | 0.088 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.33/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.465 | Not run on this backend | 0.418 | — |
| Parakeet (Biotite sequences to score) | 14.479 | 4.018 | 0.563 | 0.526 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.899 | — | 0.353 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.281 | — | 0.555 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.536 | — | 0.806 |
| Biopython (C PairwiseAligner) | — | 15.319 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 24.208 | — | 0.026 |
| parasail (C SIMD) | — | 13.029 | — | 0.015 |
| Numba (parallel) | — | 0.369 | — | 1.295 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.846 | Not run on this backend | 0.688 | — |
| Parakeet (list[str] to result) | 3.932 | 1.961 | 0.520 | 0.338 |
| Parakeet (pandas Arrow strings to result) | 3.783 | 1.344 | 0.299 | 0.335 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.662 | — | 0.723 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.749 | — | 0.285 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.007 | — | 0.257 |
| edlib (C++ Myers) | — | 7.317 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.966 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 2.340 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.290 | Not run on this backend | 1.351 | — |
| PyTorch (torch.compile float32) | 0.745 | — | 1.948 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 22.235 | — | 2.039 |
| Parakeet (tiled, 1T) | Not run on this backend | 52.104 | — | 0.447 |
| Parakeet (naive loop, 1T) | Not run on this backend | 57.637 | — | 0.231 |
| RDKit (C++ BulkTanimoto) | — | 376.358 | — | 0.389 |
| Numba (parallel) | — | 1.769 | — | 0.811 |
| SciPy (cdist jaccard) | — | 7,892.673 | — | 8.046 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.758 | Not run on this backend | 3.807 | — |
| Parakeet (comprehension) | 0.797 | Not run on this backend | 3.860 | — |
| Parakeet (Biotite atoms to result) | 1.639 | Not run on this backend | 3.739 | — |
| PyTorch (batched SVD) | 1.569 | 7.918 | 0.650 | 0.050 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.063 | — | 3.472 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.909 | — | 2.875 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.255 | — | 2.588 |
| NumPy (batched SVD) | — | 26.670 | — | 0.028 |
| Biotite (batched f32) | — | 26.989 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.124 | — | 3.079 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.345 | Not run on this backend | 0.244 | — |
| PyTorch (scatter_add) | 0.827 | — | 0.025 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.644 | — | 0.340 |
| Parakeet (scatter, 1T) | Not run on this backend | 25.288 | — | 0.245 |
| Parakeet (naive loop, 1T) | Not run on this backend | 22.938 | — | 0.233 |
| NumPy (6× bincount) | — | 37.133 | — | 0.041 |
| Numba (1T) | — | 7.861 | — | 0.268 |
| Numba (parallel) | — | 90.504 | — | 3.437 |
| PyTorch (scatter) | — | 27.207 | — | 0.031 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.110 | 2.103 | 0.539 | 0.425 |
| Parakeet (par.parfor) | 0.110 | 1.182 | 0.328 | 0.339 |
| Parakeet (NumPy) | 0.337 | 7.113 | 1.257 | 2.011 |
| Parakeet (Biotite atoms to result) | 1.624 | Not run on this backend | 4.555 | — |
| PyTorch (torch.compile) | 0.073 | — | 1.348 | — |
| JAX (jit) | 0.263 | — | 0.338 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.728 | — | 0.306 |
| NumPy (broadcast) | — | 35.711 | — | 0.044 |
| Biotite (dihedral) | — | 46.616 | — | 0.045 |
| Numba (parallel) | — | 0.401 | — | 1.067 |
| PyTorch (vectorized) | — | 14.229 | — | 0.038 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 8.559 | — | 5.818 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.450 | Not run on this backend | 0.389 | — |
| Parakeet (filter_pairs) | 2.793 | Not run on this backend | 0.453 | — |
| Parakeet (Biotite atoms to result) | 5.177 | 3.894 | 0.352 | 0.325 |
| PyTorch (cdist + nonzero) | 0.841 | — | 0.036 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.510 | — | 0.972 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.064 | — | 0.301 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.603 | — | 0.293 |
| Parakeet (loop, 1T) | Not run on this backend | 18.593 | — | 0.292 |
| SciPy (cKDTree.query_pairs) | — | 6.119 | — | 0.009 |
| Biotite (CellList) | — | 8.102 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.436 | — | 1.396 |
| SciPy (cdist full matrix) | — | 107.357 | — | 0.111 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 90.504 | 179.661 | 0.614 | 0.639 |
| Parakeet (FASTQ text pairs to result) | 136.515 | 190.075 | 0.629 | 0.696 |
| Parakeet (read comprehension) | Not run on this backend | 185.470 | — | 0.688 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 562.140 | — | 1.101 |
| Numba (parallel rolling) | — | 525.268 | — | 4.188 |
| Biotite (KmerAlphabet) | — | 7,464.748 | — | 10.264 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.855 | Not run on this backend | 0.749 | — |
| Parakeet (list[str] to result) | 7.567 | 3.878 | 0.250 | 0.207 |
| Parakeet (packed, multicore) | Not run on this backend | 1.038 | — | 0.669 |
| Parakeet (packed, 1T) | Not run on this backend | 9.525 | — | 0.543 |
| Numba (same unitig scoring, parallel) | — | 0.366 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 12.544 | Not run on this backend | 0.769 | — |
| Parakeet (list[str] to abundance) | 46.451 | 63.575 | 0.993 | 1.041 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.172 | — | 0.895 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 157.732 | — | 0.888 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 85.089 | — | 0.772 |
| Numba (parallel EC + EM) | — | 12.521 | — | 5.872 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.697 | 4.289 | 1.857 | 1.190 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.526 | — | 2.188 |
| Parakeet (1T) | Not run on this backend | 26.688 | — | 0.035 |
| Numba (parallel, 32T) | — | 12.950 | — | 13.299 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,062.518 | — | 2.061 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.354 | 1.838 | 0.714 | 0.886 |
| Parakeet (pandas, dense keys) | 1.391 | 3.029 | 0.460 | 1.272 |
| Parakeet (SeriesGroupBy .agg) | 1.378 | 3.008 | 0.321 | 0.718 |
| Parakeet (pandas, dynamic keys) | 8.620 | 21.114 | 0.769 | 1.358 |
| Parakeet (direct pd.DataFrame) | 9.125 | 31.711 | 0.565 | 1.252 |
| pandas (eager) | — | 31.274 | — | 0.045 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 44.587 | 83.656 | 0.907 | 1.719 |
| Parakeet (direct pd.DataFrame) | 49.906 | 73.040 | 0.787 | 1.716 |
| pandas (eager) | — | 55.037 | — | 0.059 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 16.291 | 26.567 | 0.704 | 1.466 |
| Parakeet (direct pd.DataFrame) | 18.736 | 28.853 | 0.483 | 0.973 |
| pandas (eager) | — | 9.630 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.060 | 1.745 | 0.338 | 0.452 |
| Parakeet (direct pd.DataFrame) | 1.708 | 3.001 | 0.207 | 0.331 |
| pandas (eager) | — | 5.571 | — | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.269 | 2.425 | 0.535 | 1.044 |
| Parakeet (direct pd.Series) | 6.298 | 2.659 | 0.386 | 0.670 |
| pandas (eager) | — | 23.522 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.512 | 5.971 | 0.534 | 0.625 |
| Parakeet (direct pd.Series) | 11.131 | 6.386 | 0.354 | 0.428 |
| pandas (eager) | — | 49.527 | — | 0.043 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.204 | 1.972 | 0.314 | 0.563 |
| Parakeet (direct pd.Series Arrow) | 1.383 | 2.717 | 0.209 | 0.351 |
| pandas (eager, object str) | — | 19.710 | — | 0.024 |
| pandas (eager, pyarrow str) | — | 22.346 | — | 0.028 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.082 | 12.094 | 0.398 | 0.871 |
| Parakeet (direct pd.Series Float64) | 9.163 | 13.554 | 0.400 | 0.438 |
| pandas (eager) | — | 28.966 | — | 0.032 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.077 | 1.827 | 0.258 | 0.348 |
| Parakeet (direct pd.DataFrame) | 1.770 | 2.709 | 0.189 | 0.309 |
| pandas (eager) | — | 23.640 | — | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.993 | 0.335 | 0.188 | 0.266 |
| Python class + NumPy (eager) | — | 1.595 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.620 | 2.327 | 0.164 | 0.204 |
| Parakeet (Alphabet LUT) | 1.678 | 1.035 | 0.156 | 0.201 |
| Parakeet (loop) | 1.161 | Not run on this backend | 0.165 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.549 | — | 0.329 |
| NumPy (broadcast) | — | 6.435 | — | 0.011 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.504 | 2.186 | 0.940 | 1.592 |
| pandas (eager) | — | 0.462 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.059 | 1.044 | 0.227 | 0.316 |
| pandas (eager) | — | 1.096 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.473 | 2.120 | 0.250 | 0.401 |
| pandas (eager) | — | 4.710 | — | 0.015 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.948 | 2.050 | 0.274 | 0.502 |
| pandas (eager) | — | 6.555 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.440 | 0.826 |
| Parakeet (comprehension) | 0.399 | 0.394 |
| Parakeet (par.* combinators) | 0.383 | 0.393 |
| Parakeet (par.map) | 0.399 | 0.380 |
| Parakeet (for loop) | 0.376 | 0.408 |
| Numba (parallel) | 0.052 | 1.135 |
| Faiss (IndexFlatL2) | 0.068 | 0.004 |
| SciPy (cKDTree) | 8.539 | 0.010 |
| scikit-learn (brute) | 1.165 | 0.019 |
| PyKeOps | 0.101 | 6.658 |
| PyTorch (cdist) | 257.699 | 0.301 |
| NumPy | 10.241 | 0.017 |
| JAX jit (blocked GEMM) | 0.705 | 0.265 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.201 | 0.464 |
| Parakeet (par.nn helpers) | 1.142 | 0.327 |
| Parakeet (comprehension) | 1.041 | 0.362 |
| Parakeet (par.* combinators) | 1.014 | 0.289 |
| Parakeet (for loop) | 0.899 | 0.290 |
| Numba (parallel) | 0.126 | 1.858 |
| PyKeOps | 0.215 | 6.593 |
| SciPy (cdist) | 1.507 | 0.010 |
| PyTorch (cdist) | 278.541 | 0.249 |
| NumPy | 10.217 | 0.011 |
| JAX jit (blocked GEMM) | 1.174 | 0.103 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.588 | 0.003 |
| Parakeet (comprehension) | 1.422 | 0.003 |
| Parakeet (par.* combinators) | 1.300 | 0.002 |
| Parakeet (par.map) | 1.440 | 0.002 |
| Parakeet (for loop) | 1.303 | 0.002 |
| Numba (parallel) | 3.105 | 0.004 |
| Faiss (IndexFlatL2) | 1.286 | 0.008 |
| SciPy (cKDTree) | 14.657 | 0.016 |
| scikit-learn (brute) | 18.975 | 0.021 |
| PyKeOps | 2.395 | 0.005 |
| PyTorch (cdist) | 246.893 | 0.275 |
| NumPy | 258.231 | 0.263 |
| JAX jit (blocked GEMM) | 5.079 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.081 | 0.006 |
| Parakeet (par.nn helpers) | 5.108 | 0.006 |
| Parakeet (comprehension) | 4.945 | 0.006 |
| Parakeet (par.* combinators) | 4.981 | 0.006 |
| Parakeet (for loop) | 4.296 | 0.005 |
| Numba (parallel) | 4.063 | 0.005 |
| PyKeOps | 4.340 | 0.006 |
| SciPy (cdist) | 78.680 | 0.074 |
| PyTorch (cdist) | 263.110 | 0.273 |
| NumPy | 299.863 | 0.278 |
| JAX jit (blocked GEMM) | 11.940 | 0.130 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.459 | 0.731 |
| Parakeet (par.nn helpers) | 1.475 | 0.715 |
| Parakeet (par.* combinators) | 1.485 | 0.843 |
| PyTorch SDPA | 630.535 | 0.643 |
| NumPy | 7.228 | 0.025 |
| JAX jit (causal SDPA) | 2.906 | 0.100 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.385 | 0.363 |
| Parakeet (par.nn helpers) | 1.475 | 0.374 |
| Parakeet (par.* combinators) | 1.357 | 0.413 |
| PyTorch (cross_entropy) | 0.502 | 0.006 |
| NumPy | 3.526 | 0.004 |
| JAX jit (blocked logsumexp) | 3.664 | 0.151 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.519 | 0.325 |
| Parakeet (comprehension) | 0.508 | 0.312 |
| Parakeet (NumPy broadcast) | 0.544 | 0.316 |
| Parakeet (for loop) | 0.504 | 0.305 |
| Numba (parallel) | 0.158 | 2.597 |
| Numba (serial) | 0.265 | 0.369 |
| PyTorch (scatter_add) | 0.457 | 0.005 |
| NumPy | 0.709 | 0.001 |
| JAX jit (segment sum) | 0.865 | 0.099 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.33 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`b0473cf810fc`](https://github.com/iskandr/parakeet/commit/b0473cf810fc8f98251cc8101d862ae3f931c7a7).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.33/benchmarks)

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
| Parakeet (planned) | 0.120 | 0.532 | 0.677 | 0.619 |
| Parakeet (source order) | 0.117 | 0.696 | 0.273 | 0.186 |
| JAX jit (factored) | 0.180 | 0.620 | 0.164 | 0.121 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.072 | 0.405 | 0.467 | 0.203 |
| Parakeet (source order) | 0.812 | 0.313 | 0.366 | 0.178 |
| JAX jit (factored) | 0.158 | 0.189 | 0.167 | 0.091 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.075 | 0.301 | 0.470 | 0.214 |
| Parakeet (source order) | 0.888 | 0.806 | 0.385 | 0.194 |
| JAX jit (factored) | 0.171 | 0.518 | 0.096 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.195 | 1.087 | 0.885 | 0.212 |
| Parakeet (separate projections) | 0.194 | 1.131 | 1.236 | 0.198 |
| JAX jit (factored) | 0.314 | 2.834 | 3.366 | 0.066 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.077 | Not run on this backend | 0.191 | — |
| Parakeet (NVRTC) | 0.077 | Not run on this backend | 0.074 | — |
| JAX jit | 0.248 | 0.619 | 0.073 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.543 | — | 0.330 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.271 | 3.371 | 0.710 | 0.811 |
| JAX jit (sorted segment reductions) | 0.478 | 5.759 | 0.292 | 0.451 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.377 | 2.042 | 0.305 | 0.300 |
| JAX jit (rolling hyperplane JVP) | 3.142 | 7.331 | 0.132 | 0.312 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.464 | 1.618 | 0.509 | 0.693 |
| JAX jit (rolling hyperplanes) | 2.788 | 3.486 | 0.174 | 0.339 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.814 | 1.389 | 0.412 | 0.606 |
| Parakeet (Arrow input) | 4.668 | 8.312 | 0.252 | 0.224 |
| pandas Categorical | — | 0.053 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.074 | 2.236 | 0.184 | 0.180 |
| JAX jit (static dictionary) | 0.165 | 0.340 | 0.072 | 0.100 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.103 | 0.815 | 0.366 | 0.571 |
| JAX jit (packed gather) | 0.163 | 0.800 | 0.089 | 0.119 |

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
| Parakeet | 0.254 | 1.513 | 1.857 | 0.270 |
| PyTorch matmul | 0.026 | 85.695 | 0.161 | 0.091 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 2.357 | 1.264 | 0.347 |
| PyTorch matmul | 0.029 | 7.308 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.257 | 1.201 | 1.736 | 0.249 |
| PyTorch matmul | 0.022 | 77.295 | 0.121 | 0.078 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.253 | 1.179 | 1.148 | 0.255 |
| PyTorch matmul | 0.029 | 8.567 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.885 | 2.503 | 0.005 | 0.464 |
| PyTorch eager | 0.212 | 11.931 | 0.001 | 0.005 |
| torch.compile | 0.217 | 0.484 | 1.087 | 2.421 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.133 | 196.214 | 5.507 | 10.894 |
| PyTorch eager | 3.280 | 44.066 | 0.004 | 0.170 |
| torch.compile | 1.577 | 21.102 | 3.250 | 5.209 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.307 | 1.280 | 2.120 | 1.055 |
| PyTorch eager | 0.045 | 0.315 | 0.080 | 0.035 |
| torch.compile | 0.056 | 0.285 | 2.534 | 6.222 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.340 | 2.498 | 2.617 | 0.910 |
| xarray with CuPy | 0.389 | — | 0.197 | — |
| xarray with NumPy | — | 3.527 | — | 0.012 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.746 | 2.264 | 0.527 | 1.963 |
| xarray with CuPy | 0.628 | — | 0.104 | — |
| xarray with NumPy | — | 10.425 | — | 0.020 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.176 | 2.918 | 0.363 | 0.380 |
| CuPy sparse | 0.396 | — | 7.278 | — |
| SciPy sparse | — | 7.941 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.307 | 1.969 | 0.410 | 0.443 |
| CuPy | 1.033 | — | 4.914 | — |
| Parakeet (Arrow batch to result) | 1.487 | 3.227 | 0.002 | 0.003 |
| NumPy | — | 0.679 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 9.991 | 17.741 | 3.019 | 1.039 |
| CuPy | 0.606 | — | 0.897 | — |
| NumPy | — | 3.994 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.091 | 0.619 | 1.425 | 1.169 |
| CuPy | 0.512 | — | 1.450 | — |
| NumPy | — | 9.832 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.271 | 0.949 | 0.542 | 0.619 |
| CuPy | 0.275 | — | 0.888 | — |
| NumPy | — | 0.733 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.119 | 0.864 | 1.068 | 0.509 |
| CuPy | 0.171 | — | 0.246 | — |
| NumPy | — | 0.513 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.274 | 1.589 | 0.703 | 0.860 |
| CuPy | 0.470 | — | 0.080 | — |
| NumPy | — | 1.350 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.107 | 0.504 | 0.787 | 0.306 |
| CuPy | 0.067 | — | 0.222 | — |
| NumPy | — | 0.415 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.166 | 0.192 | 0.195 | 0.190 |
| RDKit bulk (CPU) | 0.021 | 0.035 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.171 | 9.372 | 0.008 | 0.010 |
| RDKit parse and bulk (CPU) | 3.971 | 6.196 | 0.004 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.33/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.116 | 0.858 | 0.499 | 0.717 |
| JAX ragged_dot | 0.272 | 5.537 | 2.362 | 0.168 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.122 | 0.540 | 0.203 | 0.237 |
| CuPy | 0.234 | — | 0.509 | — |
| NumPy | — | 1.781 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.096 | 0.258 | 0.184 | 0.203 |
| CuPy | 0.141 | — | 0.148 | — |
| NumPy | — | 1.009 | — | 0.002 |

<!-- end measurements -->
