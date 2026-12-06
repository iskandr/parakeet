# Release benchmarks

<a id="overview"></a>

Parakeet v1.52.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.52.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 32.999 | 423.251 | 0.982 | 1.276 |
| Parakeet (comprehension) | 29.474 | 452.498 | 0.283 | 0.874 |
| Parakeet (par.* combinators) | 31.437 | 367.187 | 0.707 | 0.790 |
| Parakeet (par.map) | 29.474 | 434.446 | 0.269 | 0.865 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.258 | — | 0.203 | — |
| torch.compile | 17.284 | — | 4.974 | — |
| torch.compile (broadcast) | 73.588 | — | 6.708 | — |
| JAX jit | 130.131 | — | 0.334 | — |
| JAX jit (blocked GEMM) | 24.436 | 1,090.811 | 2.015 | 0.806 |
| Faiss (IndexFlatL2) | 18.298 | 195.328 | 0.087 | 0.280 |
| PyKeOps | 42.742 | 1,277.069 | 0.155 | 7.693 |
| Numba (parallel) | — | 1,728.235 | — | 3.105 |
| SciPy (cKDTree) | — | 2,822.808 | — | 3.313 |
| scikit-learn (brute) | — | 10,575.585 | — | 10.457 |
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
| Parakeet (NumPy style) · untiled | 8.853 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.493 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.941 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.537 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.305 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.648 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.408 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.689 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.730 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.130 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.832 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.858 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.169 | 1,781.996 | 1.834 | 2.195 |
| Parakeet (par.nn helpers) | 68.143 | 1,944.154 | 0.319 | 2.089 |
| Parakeet (comprehension) | 68.260 | 1,828.332 | 0.957 | 2.187 |
| Parakeet (par.* combinators) | 68.184 | 1,885.186 | 0.307 | 2.064 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.636 | — | 0.088 | — |
| torch.compile | 34.362 | — | 3.544 | — |
| torch.compile (broadcast) | 90.874 | — | 3.009 | — |
| JAX jit | 148.350 | — | 7.935 | — |
| JAX jit (blocked GEMM) | 48.956 | 3,895.747 | 1.273 | 4.889 |
| PyKeOps | 46.440 | 2,472.081 | 0.132 | 8.841 |
| Numba (parallel) | — | 2,433.357 | — | 4.345 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.952 | 472.483 | 2.690 | 0.950 |
| Parakeet (par.nn helpers) | 19.922 | 449.020 | 0.230 | 0.898 |
| Parakeet (par.* combinators) | 17.721 | 461.338 | 2.621 | 1.061 |
| CuPy | 122.951 | — | 4.382 | — |
| PyTorch SDPA | 12.517 | 109,153.178 | 0.064 | 108.299 |
| torch.compile | 12.520 | — | 0.098 | — |
| JAX jit | 22.343 | — | 3.000 | — |
| JAX jit (causal SDPA) | 22.295 | 2,048.088 | 0.521 | 2.082 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.632 | 17.092 | 0.389 | 0.326 |
| Parakeet (comprehension) | 13.327 | 24.967 | 0.329 | 0.336 |
| Parakeet (NumPy broadcast) | 13.329 | 27.704 | 0.252 | 0.339 |
| Parakeet (for loop) | 13.337 | 28.264 | 0.295 | 0.300 |
| CuPy | 26.330 | — | 0.766 | — |
| PyTorch (scatter_add) | 26.343 | 65.495 | 0.063 | 0.069 |
| torch.compile | 13.201 | — | 0.889 | — |
| JAX jit | 13.145 | — | 0.158 | — |
| JAX jit (segment sum) | 25.336 | 72.600 | 0.148 | 0.190 |
| Numba (parallel) | — | 4.901 | — | 2.659 |
| Numba (serial) | — | 45.406 | — | 0.411 |
| NumPy | — | 143.934 | — | 0.115 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 116.179 | Not run on this backend | 1.539 | — |
| Parakeet (BFS->DFS, CUDA) | 124.059 | Not run on this backend | 1.218 | — |
| XGBoost (CUDA hist, 1 tree) | 7.081 | — | 0.076 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.518 | — | 0.861 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 9.724 | — | 1.009 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 14.465 | — | 0.754 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 9.018 | — | 1.094 |
| scikit-learn (HistGB) | — | 124.562 | — | 0.137 |
| LightGBM (1 tree) | — | 5.425 | — | 0.063 |
| XGBoost (hist, 1 tree) | — | 3.998 | — | 0.021 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 74.547 | Not run on this backend | 0.079 | — |
| Parakeet (BFS->DFS, CUDA) | 81.832 | Not run on this backend | 0.085 | — |
| XGBoost (CUDA hist, 1 tree) | 6.679 | — | 0.009 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 5.882 | — | 0.013 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.966 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.855 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 9.566 | — | 0.010 |
| scikit-learn (HistGB) | — | 64.214 | — | 0.109 |
| LightGBM (1 tree) | — | 7.020 | — | 0.031 |
| XGBoost (hist, 1 tree) | — | 3.327 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.434 | 2,256.762 | 1.826 | 2.719 |
| Parakeet (par.nn helpers) | 37.436 | 2,455.937 | 0.217 | 2.658 |
| Parakeet (par.* combinators) | 37.320 | 2,411.179 | 0.516 | 2.596 |
| CuPy | 74.862 | — | 0.534 | — |
| PyTorch (cross_entropy) | 21.439 | 830.395 | 0.022 | 0.943 |
| torch.compile | 11.597 | — | 1.681 | — |
| JAX jit | 15.406 | — | 4.659 | — |
| JAX jit (blocked logsumexp) | 21.356 | 1,802.422 | 0.685 | 1.700 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.091 | 36.805 | 0.529 | 0.156 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.685 | 34.805 | 8.546 | 6.893 | 6.3e-07 | 8.6e-08 | 134 |
| Parakeet par.nn.Module FP32 | 2.564 | 36.871 | 5.161 | 7.556 | 6.1e-07 | 9.6e-08 | 108 |
| Parakeet NumPy functional TF32 | 2.147 | Not run on this backend | 6.248 | — | 7.4e-05 | — | 114 |
| Parakeet par.nn.Module TF32 | 2.318 | Not run on this backend | 5.142 | — | 7.5e-05 | — | 108 |
| torch.compile FP32 | 3.213 | 52.238 | 13.930 | 28.388 | 4.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.194 | — | 4.963 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 3.186 | — | 8.407 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.170 | 32.414 | 18.540 | 1.365 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.921 | — | 6.239 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.062 | 196.802 | 0.063 | 0.532 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.499 | 566.242 | 8.345 | 15.459 | 8.9e-07 | 2.3e-07 | 205 |
| Parakeet par.nn.Module FP32 | 13.957 | 636.773 | 5.923 | 15.181 | 8.8e-07 | 2.1e-07 | 195 |
| Parakeet NumPy functional TF32 | 7.151 | Not run on this backend | 6.625 | — | 7.9e-05 (1 outlier leaf) | — | 213 |
| Parakeet par.nn.Module TF32 | 6.568 | Not run on this backend | 4.514 | — | 7.9e-05 (1 outlier leaf) | — | 203 |
| torch.compile FP32 | 9.267 | 152.301 | 10.913 | 14.644 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.225 | — | 8.029 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 5.454 | — | 8.224 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.294 | 277.198 | 30.146 | 1.452 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.993 | — | 7.681 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.896 | 1,103.354 | 0.086 | 1.606 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 57.773 | 2,321.051 | 8.147 | 29.189 | 8.6e-07 | 1.2e-07 | 288 |
| Parakeet par.nn.Module FP32 | 59.442 | 2,258.171 | 8.659 | 28.976 | 8.6e-07 | 1.2e-07 | 274 |
| Parakeet NumPy functional TF32 | 27.942 | Not run on this backend | 6.239 | — | 8.2e-05 (5 outlier leaves) | — | 300 |
| Parakeet par.nn.Module TF32 | 28.059 | Not run on this backend | 6.029 | — | 8.2e-05 (4 outlier leaves) | — | 286 |
| torch.compile FP32 | 45.137 | 848.196 | 22.924 | 21.251 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.579 | — | 12.919 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.887 | — | 13.021 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.382 | 1,174.740 | 38.833 | 2.792 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.814 | — | 12.318 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.52.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.294 | 0.570 |
| Parakeet TF32 PTX | 7.338 | 14.206 |
| Parakeet TF32 NVRTC | 7.136 | 11.524 |
| Parakeet TF32 nvcc | 7.109 | 11.321 |
| torch.compile FP32 | 10.161 | 11.540 |
| torch.compile TF32 | 5.313 | 6.916 |
| torch.compile SDPA TF32 | 5.288 | 7.394 |
| JAX jit FP32 | 10.317 | 24.223 |
| JAX jit TF32 | 5.259 | 6.492 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.511 | 1,362.510 | 0.480 | 3.045 |
| Parakeet (2D comprehension) | 24.374 | 1,179.131 | 0.291 | 1.342 |
| PyTorch (CUDA eager) | 301.877 | — | 0.345 | — |
| PyTorch (CUDA torch.compile) | 16.207 | — | 76.484 | — |
| JAX (CUDA jit) | 21.319 | — | 4.238 | — |
| Numba (parallel) | — | 1,143.403 | — | 2.011 |
| PyTorch (shifted stencil) | — | 16,130.814 | — | 15.927 |
| JAX (jit shifted stencil) | — | 2,308.940 | — | 3.252 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 27.012 | 734.675 | 1.599 | 1.247 |
| Parakeet (online parfor, O(N) mem) | 864.318 | 1,159.261 | 1.246 | 1.684 |
| PyTorch (CUDA eager) | 46.286 | — | 0.223 | — |
| PyTorch (CUDA torch.compile) | 15.981 | — | 19.033 | — |
| JAX (CUDA jit) | 12.239 | — | 4.227 | — |
| SciPy (cdist + logsumexp) | — | 22,725.108 | — | 22.220 |
| Numba (parallel online) | — | 1,146.155 | — | 3.573 |
| PyTorch (cdist + logsumexp) | — | 2,648.083 | — | 2.647 |
| JAX (jit + logsumexp) | — | 1,592.456 | — | 1.691 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.621 | 639.538 | 0.232 | 0.854 |
| Parakeet (NumPy vectorized) | 26.250 | 654.305 | 0.402 | 1.013 |
| PyTorch (CUDA eager) | 874.017 | — | 0.876 | — |
| JAX (CUDA jit) | 34.627 | — | 0.157 | — |
| NumPy (vectorized RK4) | — | 30,768.039 | — | 45.978 |
| Numba (parallel) | — | 638.668 | — | 1.224 |
| PyTorch (vectorized RK4) | — | 11,080.767 | — | 9.513 |
| JAX (jit + fori_loop) | — | 5,693.977 | — | 5.263 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.454 | 934.346 | 1.378 | 1.378 |
| Parakeet (par.value_and_grad) | 67.876 | 2,863.723 | 0.745 | 3.535 |
| Parakeet (closed-form grad) | 67.767 | 2,523.612 | 0.677 | 3.095 |
| PyTorch (CUDA autograd) | 35.134 | — | 0.117 | — |
| JAX (CUDA jit + value_and_grad) | 31.170 | — | 0.344 | — |
| NumPy (vectorized GD) | — | 2,234.333 | — | 2.443 |
| Numba (parallel) | — | 126.305 | — | 1.540 |
| PyTorch (autograd GD) | — | 5,745.856 | — | 7.253 |
| JAX (jit + value_and_grad) | — | 4,853.598 | — | 5.351 |
| scikit-learn (L-BFGS solver) | — | 579.247 | — | 0.543 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.331 | 20.309 | 0.277 | 0.683 |
| JAX (sorted segment sum) | 6.563 | — | 0.148 | — |
| Parakeet (comprehension) | Not run on this backend | 18.603 | — | 0.335 |
| Parakeet (loop, 1T) | Not run on this backend | 19.905 | — | 0.339 |
| SciPy (scipy.sparse CSR) | — | 57.859 | — | 0.064 |
| Numba (parallel) | — | 16.118 | — | 1.067 |
| PyTorch (sparse CSR mm) | — | 22.404 | — | 0.049 |
| JAX (jit segment_sum) | — | 170.140 | — | 0.416 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.553 | 1.592 | 0.292 | 0.240 |
| JAX (batched anti-diagonals) | 3.763 | — | 0.131 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.027 | — | 0.256 |
| Numba (parallel) | — | 0.909 | — | 1.014 |
| NumPy (anti-diagonal batched) | — | 1,045.806 | — | 1.041 |
| PyTorch (anti-diagonal batched) | — | 168.835 | — | 0.156 |
| JAX (vmap + lax.scan) | — | 59.729 | — | 0.396 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.729 | 2.264 | 0.341 | 0.282 |
| JAX (jit + lax.scan) | 3.094 | 35.474 | 0.142 | 0.246 |
| NumPy (batched vectorized) | — | 384.512 | — | 0.397 |
| Numba (parallel) | — | 2.120 | — | 1.665 |
| PyTorch (batched vectorized) | — | 69.732 | — | 0.079 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.180 | 4.142 | 0.477 | 2.053 |
| Parakeet (par.map) | 0.177 | Not run on this backend | 0.302 | — |
| Parakeet (comprehension) | 0.171 | 4.311 | 0.264 | 0.192 |
| PyTorch (torch.compile) | 0.128 | — | 3.669 | — |
| PyTorch (eager) | 0.663 | — | 0.093 | — |
| JAX (jit) | 0.354 | — | 0.165 | — |
| Parakeet (par operators) | Not run on this backend | 3.814 | — | 0.207 |
| Parakeet (loop, 1T) | Not run on this backend | 3.844 | — | 0.194 |
| NumPy (broadcast) | — | 119.433 | — | 0.142 |
| Numba (parallel) | — | 1.989 | — | 1.037 |
| Numba (1T) | — | 83.625 | — | 0.328 |
| PyTorch (CPU) | — | 1,012.256 | — | 1.148 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.159 | Not run on this backend | 0.246 | — |
| Parakeet (comprehension) | 0.195 | 8.652 | 0.238 | 0.184 |
| JAX (jit) | 4.474 | — | 0.128 | — |
| Parakeet (par operators) | Not run on this backend | 3.722 | — | 0.194 |
| Parakeet (loop, 1T) | Not run on this backend | 88.823 | — | 0.247 |
| NumPy (vectorized) | — | 1,048.529 | — | 0.994 |
| Numba (parallel) | — | 5.931 | — | 0.629 |
| Numba (1T) | — | 80.275 | — | 0.284 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.379 | Not run on this backend | 0.414 | — |
| Parakeet (NumPy) | 0.383 | 1.264 | 0.423 | 0.221 |
| Parakeet (comprehension) | 0.382 | 1.172 | 0.428 | 0.229 |
| PyTorch (torch.compile) | 0.478 | — | 1.026 | — |
| JAX (jit) | 0.487 | — | 1.878 | — |
| Parakeet (par operators) | Not run on this backend | 1.391 | — | 0.267 |
| Parakeet (loop, 1T) | Not run on this backend | 19.012 | — | 0.294 |
| NumPy (broadcast) | — | 922.032 | — | 0.930 |
| Numba (parallel) | — | 1.780 | — | 0.511 |
| PyTorch (broadcast) | — | 289.372 | — | 0.269 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 10.460 | 23.654 | 0.521 | 0.423 |
| Parakeet (par.parfor) | 4.948 | Not run on this backend | 0.282 | — |
| Parakeet (comprehension) | 4.474 | 24.490 | 0.299 | 0.349 |
| PyTorch (torch.compile) | 0.281 | — | 3.000 | — |
| JAX (jit) | 2.452 | — | 0.079 | — |
| Parakeet (par operators) | Not run on this backend | 21.203 | — | 0.292 |
| Parakeet (loop, 1T) | Not run on this backend | 32.816 | — | 0.298 |
| NumPy (slicing) | — | 23.548 | — | 0.036 |
| Numba (parallel) | — | 2.202 | — | 0.699 |
| PyTorch (conv2d) | — | 58.545 | — | 0.071 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.673 | Not run on this backend | 0.239 | — |
| JAX (associative_scan) | 0.782 | — | 1.390 | — |
| Parakeet (parallel scan) | Not run on this backend | 19.943 | — | 0.232 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.441 | — | 0.239 |
| Parakeet (1T) | Not run on this backend | 30.287 | — | 0.190 |
| SciPy (lfilter) | — | 56.675 | — | 0.062 |
| Numba (1T) | — | 18.907 | — | 0.145 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.486 | 16.865 | 0.825 | 0.501 |
| Parakeet (comprehension) | 1.533 | 17.103 | 0.648 | 0.492 |
| PyTorch (torch.compile) | 0.365 | — | 1.838 | — |
| JAX (jit) | 1.009 | — | 0.411 | — |
| Parakeet (loop, 1T) | Not run on this backend | 80.407 | — | 0.409 |
| NumPy (matmul + add.at) | — | 120.794 | — | 0.121 |
| Numba (parallel) | — | 8.686 | — | 3.096 |
| PyTorch (cdist + scatter) | — | 238.101 | — | 0.235 |
| scikit-learn (KMeans, 1 iter) | — | 49.172 | — | 0.107 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.52.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 12.460 | Not run on this backend | 0.438 | — |
| Parakeet (Biotite sequences to score) | 15.230 | 3.899 | 0.610 | 0.447 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.686 | — | 0.388 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.550 | — | 0.505 |
| Parakeet (traceback, 1T) | Not run on this backend | 15.750 | — | 0.448 |
| Biopython (C PairwiseAligner) | — | 14.333 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 22.692 | — | 0.025 |
| parasail (C SIMD) | — | 12.550 | — | 0.014 |
| Numba (parallel) | — | 0.343 | — | 1.244 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 2.008 | Not run on this backend | 0.565 | — |
| Parakeet (list[str] to result) | 3.843 | 2.091 | 0.469 | 0.252 |
| Parakeet (pandas Arrow strings to result) | 3.452 | 1.646 | 0.278 | 0.265 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.737 | — | 0.653 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.702 | — | 0.207 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.902 | — | 0.229 |
| edlib (C++ Myers) | — | 6.872 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.684 | — | 0.005 |
| Numba (parallel) | — | 0.168 | — | 2.411 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.297 | Not run on this backend | 1.403 | — |
| PyTorch (torch.compile float32) | 0.750 | — | 2.467 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 19.956 | — | 2.242 |
| Parakeet (tiled, 1T) | Not run on this backend | 49.819 | — | 0.418 |
| Parakeet (naive loop, 1T) | Not run on this backend | 55.585 | — | 0.229 |
| RDKit (C++ BulkTanimoto) | — | 360.099 | — | 0.358 |
| Numba (parallel) | — | 1.686 | — | 0.761 |
| SciPy (cdist jaccard) | — | 7,394.601 | — | 7.377 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 12.035 | Not run on this backend | 4.211 | — |
| Parakeet (comprehension) | 11.299 | Not run on this backend | 4.388 | — |
| Parakeet (Biotite atoms to result) | 11.799 | Not run on this backend | 4.542 | — |
| PyTorch (batched SVD) | 1.634 | 6.785 | 0.692 | 0.032 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.946 | — | 2.393 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.996 | — | 2.632 |
| Parakeet (naive loop, 1T) | Not run on this backend | 10.799 | — | 1.831 |
| NumPy (batched SVD) | — | 26.192 | — | 0.026 |
| Biotite (batched f32) | — | 26.740 | — | 0.027 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.939 | — | 2.290 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.376 | Not run on this backend | 0.283 | — |
| PyTorch (scatter_add) | 0.836 | — | 0.032 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 22.797 | — | 0.313 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.544 | — | 0.198 |
| Parakeet (naive loop, 1T) | Not run on this backend | 28.503 | — | 0.198 |
| NumPy (6× bincount) | — | 41.368 | — | 0.054 |
| Numba (1T) | — | 9.087 | — | 0.258 |
| Numba (parallel) | — | 48.726 | — | 3.376 |
| PyTorch (scatter) | — | 29.725 | — | 0.036 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.155 | 4.579 | 0.562 | 0.375 |
| Parakeet (par.parfor) | 0.158 | 1.339 | 0.332 | 0.253 |
| Parakeet (NumPy) | 0.390 | 8.662 | 1.239 | 1.165 |
| Parakeet (Biotite atoms to result) | 2.213 | Not run on this backend | 4.650 | — |
| PyTorch (torch.compile) | 0.078 | — | 1.512 | — |
| JAX (jit) | 0.274 | — | 0.353 | — |
| Parakeet (loop, 1T) | Not run on this backend | 13.018 | — | 0.383 |
| NumPy (broadcast) | — | 36.111 | — | 0.063 |
| Biotite (dihedral) | — | 41.801 | — | 0.042 |
| Numba (parallel) | — | 0.364 | — | 1.203 |
| PyTorch (vectorized) | — | 15.826 | — | 0.055 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.269 | — | 4.233 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.627 | Not run on this backend | 0.419 | — |
| Parakeet (filter_pairs) | 2.966 | Not run on this backend | 0.486 | — |
| Parakeet (Biotite atoms to result) | 6.074 | 9.722 | 0.395 | 0.310 |
| PyTorch (cdist + nonzero) | 0.841 | — | 0.039 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.470 | — | 0.785 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.085 | — | 0.264 |
| Parakeet (par.filter_pairs) | Not run on this backend | 9.029 | — | 0.263 |
| Parakeet (loop, 1T) | Not run on this backend | 18.234 | — | 0.249 |
| SciPy (cKDTree.query_pairs) | — | 5.524 | — | 0.012 |
| Biotite (CellList) | — | 7.030 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.365 | — | 1.224 |
| SciPy (cdist full matrix) | — | 97.664 | — | 0.105 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 126.695 | 158.202 | 0.719 | 0.562 |
| Parakeet (FASTQ text pairs to result) | 144.460 | 139.910 | 0.712 | 0.555 |
| Parakeet (read comprehension) | Not run on this backend | 163.081 | — | 0.653 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 543.096 | — | 0.906 |
| Numba (parallel rolling) | — | 496.388 | — | 4.048 |
| Biotite (KmerAlphabet) | — | 6,034.329 | — | 9.037 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 9.231 | Not run on this backend | 0.725 | — |
| Parakeet (list[str] to result) | 10.872 | 4.676 | 0.241 | 0.191 |
| Parakeet (packed, multicore) | Not run on this backend | 3.595 | — | 0.563 |
| Parakeet (packed, 1T) | Not run on this backend | 9.647 | — | 0.450 |
| Numba (same unitig scoring, parallel) | — | 0.313 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 13.155 | Not run on this backend | 0.775 | — |
| Parakeet (list[str] to abundance) | 48.003 | 56.291 | 0.995 | 1.141 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.844 | — | 0.688 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 140.154 | — | 0.686 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 74.228 | — | 0.612 |
| Numba (parallel EC + EM) | — | 10.574 | — | 4.371 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 33.431 | 6.508 | 1.809 | 1.046 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 8.443 | — | 1.665 |
| Parakeet (1T) | Not run on this backend | 32.247 | — | 0.037 |
| Numba (parallel, 32T) | — | 10.732 | — | 12.496 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,829.873 | — | 1.852 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.303 | 1.543 | 0.816 | 0.632 |
| Parakeet (pandas, dense keys) | 1.325 | 1.945 | 0.455 | 0.786 |
| Parakeet (SeriesGroupBy .agg) | 1.338 | 2.138 | 0.309 | 0.485 |
| Parakeet (pandas, dynamic keys) | 9.622 | 14.033 | 0.925 | 0.919 |
| Parakeet (direct pd.DataFrame) | 10.129 | 14.064 | 0.598 | 0.935 |
| pandas (eager) | — | 19.193 | — | 0.026 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 20.603 | 33.738 | 1.035 | 1.338 |
| Parakeet (direct pd.DataFrame) | 21.131 | 18.922 | 0.788 | 1.258 |
| pandas (eager) | — | 36.880 | — | 0.037 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 23.545 | 14.102 | 0.738 | 0.907 |
| Parakeet (direct pd.DataFrame) | 17.813 | 18.825 | 0.587 | 0.663 |
| pandas (eager) | — | 7.415 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.217 | 6.651 | 0.303 | 0.298 |
| Parakeet (direct pd.DataFrame) | 4.450 | 7.556 | 0.202 | 0.269 |
| pandas (eager) | — | 4.836 | — | 0.015 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.332 | 6.316 | 0.315 | 0.555 |
| Parakeet (direct pd.Series) | 9.243 | 6.756 | 0.225 | 0.278 |
| pandas (eager) | — | 20.107 | — | 0.025 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.148 | 44.830 | 0.695 | 0.516 |
| Parakeet (direct pd.Series) | 11.915 | 43.158 | 0.424 | 0.383 |
| pandas (eager) | — | 43.105 | — | 0.041 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.029 | 1.490 | 0.351 | 0.399 |
| Parakeet (direct pd.Series Arrow) | 1.517 | 2.268 | 0.240 | 0.247 |
| pandas (eager, object str) | — | 15.576 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 17.447 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.060 | 12.560 | 0.439 | 0.560 |
| Parakeet (direct pd.Series Float64) | 11.703 | 11.078 | 0.328 | 0.374 |
| pandas (eager) | — | 25.237 | — | 0.032 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.250 | 2.663 | 0.277 | 0.313 |
| Parakeet (direct pd.DataFrame) | 1.647 | 3.434 | 0.203 | 0.283 |
| pandas (eager) | — | 20.016 | — | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.911 | 0.218 | 0.216 | 0.218 |
| Python class + NumPy (eager) | — | 1.294 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.537 | 2.162 | 0.191 | 0.166 |
| Parakeet (Alphabet LUT) | 1.610 | 0.963 | 0.188 | 0.266 |
| Parakeet (loop) | 1.094 | Not run on this backend | 0.191 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.373 | — | 0.177 |
| NumPy (broadcast) | — | 5.111 | — | 0.006 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 17.855 | 1.189 | 1.081 | 1.201 |
| pandas (eager) | — | 0.395 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.763 | 1.172 | 0.268 | 0.216 |
| pandas (eager) | — | 0.897 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.349 | 1.837 | 0.279 | 0.265 |
| pandas (eager) | — | 3.506 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.396 | 1.905 | 0.316 | 0.389 |
| pandas (eager) | — | 2.941 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.399 | 0.898 |
| Parakeet (comprehension) | 0.442 | 0.360 |
| Parakeet (par.* combinators) | 0.344 | 0.372 |
| Parakeet (par.map) | 0.488 | 0.347 |
| Parakeet (for loop) | 0.413 | 0.381 |
| Numba (parallel) | 0.041 | 1.362 |
| Faiss (IndexFlatL2) | 0.058 | 0.006 |
| SciPy (cKDTree) | 9.139 | 0.010 |
| scikit-learn (brute) | 1.107 | 0.020 |
| PyKeOps | 0.081 | 6.443 |
| PyTorch (cdist) | 200.020 | 0.269 |
| NumPy | 8.751 | 0.016 |
| JAX jit (blocked GEMM) | 0.649 | 0.211 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.266 | 0.376 |
| Parakeet (par.nn helpers) | 1.159 | 0.239 |
| Parakeet (comprehension) | 1.205 | 0.274 |
| Parakeet (par.* combinators) | 1.124 | 0.230 |
| Parakeet (for loop) | 2.110 | 0.272 |
| Numba (parallel) | 0.118 | 1.632 |
| PyKeOps | 0.212 | 6.175 |
| SciPy (cdist) | 1.531 | 0.010 |
| PyTorch (cdist) | 203.432 | 0.219 |
| NumPy | 9.632 | 0.012 |
| JAX jit (blocked GEMM) | 1.772 | 0.102 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.609 | 0.004 |
| Parakeet (comprehension) | 1.479 | 0.002 |
| Parakeet (par.* combinators) | 1.351 | 0.002 |
| Parakeet (par.map) | 1.414 | 0.002 |
| Parakeet (for loop) | 1.461 | 0.002 |
| Numba (parallel) | 2.743 | 0.004 |
| Faiss (IndexFlatL2) | 0.824 | 0.007 |
| SciPy (cKDTree) | 14.006 | 0.019 |
| scikit-learn (brute) | 17.722 | 0.018 |
| PyKeOps | 2.188 | 6.178 |
| PyTorch (cdist) | 202.371 | 0.227 |
| NumPy | 241.418 | 0.245 |
| JAX jit (blocked GEMM) | 5.104 | 0.106 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.961 | 0.006 |
| Parakeet (par.nn helpers) | 3.913 | 0.005 |
| Parakeet (comprehension) | 3.953 | 0.005 |
| Parakeet (par.* combinators) | 4.007 | 0.005 |
| Parakeet (for loop) | 9.705 | 0.304 |
| Numba (parallel) | 3.972 | 0.005 |
| PyKeOps | 4.166 | 6.027 |
| SciPy (cdist) | 80.980 | 0.081 |
| PyTorch (cdist) | 218.964 | 0.215 |
| NumPy | 285.417 | 0.266 |
| JAX jit (blocked GEMM) | 13.110 | 0.126 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.909 | 0.434 |
| Parakeet (par.nn helpers) | 1.852 | 0.411 |
| Parakeet (par.* combinators) | 1.877 | 0.487 |
| PyTorch SDPA | 532.789 | 0.530 |
| NumPy | 6.705 | 0.036 |
| JAX jit (causal SDPA) | 3.198 | 0.107 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.441 | 0.304 |
| Parakeet (par.nn helpers) | 1.350 | 0.313 |
| Parakeet (par.* combinators) | 1.285 | 0.339 |
| PyTorch (cross_entropy) | 0.477 | 0.022 |
| NumPy | 3.856 | 0.005 |
| JAX jit (blocked logsumexp) | 3.819 | 0.175 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.600 | 0.296 |
| Parakeet (comprehension) | 0.613 | 0.288 |
| Parakeet (NumPy broadcast) | 0.504 | 0.286 |
| Parakeet (for loop) | 0.629 | 0.280 |
| Numba (parallel) | 0.141 | 2.467 |
| Numba (serial) | 0.265 | 0.378 |
| PyTorch (scatter_add) | 0.429 | 0.001 |
| NumPy | 0.675 | 0.001 |
| JAX jit (segment sum) | 0.962 | 0.115 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.52.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`514c28effe2d`](https://github.com/iskandr/parakeet/commit/514c28effe2dad507bacc80a9cd764ad48dfc229).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.52.0/benchmarks)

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
| Parakeet (planned) | 0.124 | 0.639 | 0.712 | 0.731 |
| Parakeet (source order) | 0.126 | 0.514 | 0.264 | 0.197 |
| JAX jit (factored) | 0.190 | 0.800 | 0.176 | 0.116 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.077 | 0.509 | 0.460 | 0.202 |
| Parakeet (source order) | 0.825 | 0.355 | 0.353 | 0.174 |
| JAX jit (factored) | 0.174 | 0.210 | 0.166 | 0.077 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.077 | 0.371 | 0.460 | 0.216 |
| Parakeet (source order) | 0.896 | 0.719 | 0.378 | 0.184 |
| JAX jit (factored) | 0.198 | 0.398 | 0.118 | 0.070 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.200 | 1.103 | 0.900 | 0.255 |
| Parakeet (separate projections) | 0.198 | 1.232 | 1.236 | 0.202 |
| JAX jit (factored) | 0.335 | 3.098 | 3.536 | 0.139 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.077 | Not run on this backend | 0.216 | — |
| Parakeet (NVRTC) | 0.076 | Not run on this backend | 0.075 | — |
| JAX jit | 0.206 | 0.483 | 0.076 | 0.022 |
| Parakeet (CPU) | Not run on this backend | 0.175 | — | 0.251 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.382 | 2.669 | 0.764 | 0.799 |
| JAX jit (sorted segment reductions) | 0.532 | 5.672 | 0.402 | 0.452 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.494 | 2.012 | 0.346 | 0.296 |
| JAX jit (rolling hyperplane JVP) | 3.184 | 7.598 | 0.180 | 0.323 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.487 | 1.450 | 0.575 | 0.649 |
| JAX jit (rolling hyperplanes) | 3.065 | 4.675 | 0.220 | 0.343 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 3.522 | 1.621 | 1.599 | 0.619 |
| Parakeet (Arrow input) | 8.023 | 9.784 | 0.385 | 0.231 |
| pandas Categorical | — | 0.073 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.134 | 2.199 | 0.293 | 0.191 |
| JAX jit (static dictionary) | 0.260 | 0.391 | 0.144 | 0.117 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.249 | 0.779 | 0.583 | 0.567 |
| JAX jit (packed gather) | 0.308 | 0.758 | 0.144 | 0.111 |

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
| Parakeet | 0.354 | 1.150 | 2.067 | 0.243 |
| PyTorch matmul | 0.043 | 70.986 | 0.192 | 0.072 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.350 | 2.139 | 1.309 | 0.243 |
| PyTorch matmul | 0.070 | 6.901 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 1.167 | 2.019 | 0.230 |
| PyTorch matmul | 0.033 | 71.428 | 0.163 | 0.071 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.350 | 1.242 | 1.311 | 0.243 |
| PyTorch matmul | 0.068 | 8.190 | 0.000 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.115 | 10.282 | 0.029 | 0.403 |
| PyTorch eager | 0.397 | 15.961 | 0.002 | 0.006 |
| torch.compile | 0.374 | 0.475 | 1.451 | 2.058 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 11.192 | 147.970 | 10.720 | 7.121 |
| PyTorch eager | 5.033 | 56.219 | 0.006 | 0.091 |
| torch.compile | 2.028 | 41.024 | 9.051 | 6.327 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.382 | 1.449 | 2.732 | 1.034 |
| PyTorch eager | 0.066 | 0.487 | 0.135 | 0.025 |
| torch.compile | 0.111 | 0.236 | 4.606 | 16.490 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.338 | 2.005 | 2.634 | 0.797 |
| xarray with CuPy | 0.383 | — | 0.295 | — |
| xarray with NumPy | — | 3.570 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.668 | 2.529 | 0.520 | 1.776 |
| xarray with CuPy | 0.631 | — | 0.107 | — |
| xarray with NumPy | — | 9.790 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.317 | 2.304 | 1.023 | 0.319 |
| CuPy sparse | 0.805 | — | 14.231 | — |
| SciPy sparse | — | 6.812 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.462 | 1.885 | 0.616 | 0.337 |
| CuPy | 2.249 | — | 8.776 | — |
| Parakeet (Arrow batch to result) | 2.367 | 2.823 | 0.004 | 0.002 |
| NumPy | — | 0.496 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 12.395 | 7.485 | 4.384 | 0.941 |
| CuPy | 1.263 | — | 1.548 | — |
| NumPy | — | 4.228 | — | 0.007 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.224 | 0.849 | 2.064 | 0.977 |
| CuPy | 1.140 | — | 2.451 | — |
| NumPy | — | 2.264 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.518 | 1.080 | 0.786 | 0.537 |
| CuPy | 0.624 | — | 1.507 | — |
| NumPy | — | 0.703 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.287 | 0.868 | 2.104 | 0.450 |
| CuPy | 0.402 | — | 0.391 | — |
| NumPy | — | 0.451 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.533 | 1.802 | 0.948 | 0.748 |
| CuPy | 1.424 | — | 0.129 | — |
| NumPy | — | 1.255 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.256 | 0.524 | 1.192 | 0.255 |
| CuPy | 0.159 | — | 0.357 | — |
| NumPy | — | 0.335 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.388 | 0.239 | 0.277 | 0.160 |
| RDKit bulk (CPU) | 0.037 | 0.025 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.607 | 8.350 | 0.014 | 0.009 |
| RDKit parse and bulk (CPU) | 7.432 | 5.088 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.52.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.307 | 0.773 | 0.809 | 0.613 |
| JAX ragged_dot | 0.371 | 5.927 | 4.207 | 0.161 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.259 | 0.544 | 0.307 | 0.229 |
| CuPy | 0.537 | — | 0.918 | — |
| NumPy | — | 1.588 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.232 | 0.351 | 0.272 | 0.176 |
| CuPy | 0.320 | — | 0.244 | — |
| NumPy | — | 0.964 | — | 0.001 |

<!-- end measurements -->
