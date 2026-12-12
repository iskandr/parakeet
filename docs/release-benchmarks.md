# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.19 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.19) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.715 | 512.877 | 0.994 | 1.781 |
| Parakeet (comprehension) | 29.708 | 514.677 | 0.279 | 1.038 |
| Parakeet (par.* combinators) | 31.580 | 442.208 | 0.715 | 0.938 |
| Parakeet (par.map) | 29.671 | 504.452 | 0.270 | 0.960 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.341 | — | 0.196 | — |
| torch.compile | 17.911 | — | 4.809 | — |
| torch.compile (broadcast) | 73.836 | — | 6.718 | — |
| JAX jit | 130.843 | — | 0.345 | — |
| JAX jit (blocked GEMM) | 24.541 | 869.054 | 1.992 | 1.113 |
| Faiss (IndexFlatL2) | 18.437 | 1,433.617 | 0.088 | 1.455 |
| PyKeOps | 42.951 | 1,343.162 | 0.155 | 9.065 |
| Numba (parallel) | — | 1,823.937 | — | 3.412 |
| SciPy (cKDTree) | — | 3,416.190 | — | 3.493 |
| scikit-learn (brute) | — | 11,692.049 | — | 17.184 |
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
| Parakeet (NumPy style) · untiled | 7.412 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.424 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.458 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.476 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.414 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.587 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.431 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.545 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 112.732 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.830 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.644 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.730 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.430 | 2,808.030 | 1.837 | 3.195 |
| Parakeet (par.nn helpers) | 68.528 | 2,706.379 | 0.335 | 3.088 |
| Parakeet (comprehension) | 68.526 | 2,797.166 | 0.991 | 3.123 |
| Parakeet (par.* combinators) | 68.550 | 2,517.219 | 0.334 | 2.994 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.697 | — | 0.088 | — |
| torch.compile | 34.417 | — | 3.482 | — |
| torch.compile (broadcast) | 91.152 | — | 2.961 | — |
| JAX jit | 148.870 | — | 7.621 | — |
| JAX jit (blocked GEMM) | 48.807 | 4,401.365 | 1.308 | 5.390 |
| PyKeOps | 46.776 | 2,574.098 | 0.134 | 8.850 |
| Numba (parallel) | — | 2,438.906 | — | 4.368 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.991 | 557.852 | 2.724 | 1.298 |
| Parakeet (par.nn helpers) | 20.005 | 546.925 | 0.240 | 1.322 |
| Parakeet (par.* combinators) | 15.926 | 550.643 | 2.651 | 1.423 |
| CuPy | 123.244 | — | 4.250 | — |
| PyTorch SDPA | 12.516 | 118,243.571 | 0.056 | 119.283 |
| torch.compile | 12.553 | — | 0.099 | — |
| JAX jit | 22.268 | — | 2.988 | — |
| JAX jit (causal SDPA) | 22.282 | 2,016.490 | 0.510 | 2.423 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.420 | 19.384 | 0.400 | 0.327 |
| Parakeet (comprehension) | 13.333 | 20.674 | 0.340 | 0.316 |
| Parakeet (NumPy broadcast) | 13.342 | 22.713 | 0.267 | 0.315 |
| Parakeet (for loop) | 13.334 | 20.071 | 0.292 | 0.322 |
| CuPy | 26.355 | — | 0.780 | — |
| PyTorch (scatter_add) | 26.326 | 61.937 | 0.060 | 0.113 |
| torch.compile | 13.199 | — | 0.868 | — |
| JAX jit | 13.063 | — | 0.155 | — |
| JAX jit (segment sum) | 25.241 | 54.729 | 0.143 | 0.144 |
| Numba (parallel) | — | 3.020 | — | 2.452 |
| Numba (serial) | — | 41.716 | — | 0.395 |
| NumPy | — | 107.990 | — | 0.109 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 106.953 | Not run on this backend | 1.300 | — |
| Parakeet (BFS->DFS, CUDA) | 112.533 | Not run on this backend | 1.106 | — |
| XGBoost (CUDA hist, 1 tree) | 7.808 | — | 0.058 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 26.850 | — | 1.091 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 16.186 | — | 1.196 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 26.029 | — | 1.015 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 13.646 | — | 1.354 |
| scikit-learn (HistGB) | — | 78.108 | — | 0.157 |
| LightGBM (1 tree) | — | 4.335 | — | 0.038 |
| XGBoost (hist, 1 tree) | — | 2.980 | — | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.544 | Not run on this backend | 0.068 | — |
| Parakeet (BFS->DFS, CUDA) | 71.842 | Not run on this backend | 0.077 | — |
| XGBoost (CUDA hist, 1 tree) | 4.989 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 10.049 | — | 0.012 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.588 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 10.186 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.622 | — | 0.006 |
| scikit-learn (HistGB) | — | 57.802 | — | 0.072 |
| LightGBM (1 tree) | — | 7.563 | — | 0.033 |
| XGBoost (hist, 1 tree) | — | 3.547 | — | 0.030 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.596 | 2,597.907 | 1.597 | 2.824 |
| Parakeet (par.nn helpers) | 37.580 | 2,651.771 | 0.232 | 2.799 |
| Parakeet (par.* combinators) | 37.422 | 2,741.141 | 0.535 | 3.001 |
| CuPy | 75.120 | — | 0.540 | — |
| PyTorch (cross_entropy) | 19.417 | 836.240 | 0.022 | 0.879 |
| torch.compile | 11.619 | — | 1.655 | — |
| JAX jit | 15.473 | — | 4.653 | — |
| JAX jit (blocked logsumexp) | 21.410 | 2,039.011 | 0.697 | 2.099 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.378 | 23.980 | 0.400 | 0.153 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.118 | 34.518 | 7.411 | 9.706 | 4.9e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.199 | 29.604 | 4.264 | 9.228 | 4.4e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 1.976 | Not run on this backend | 8.917 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 1.706 | Not run on this backend | 6.152 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 2.584 | 50.416 | 11.148 | 27.161 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.569 | — | 3.959 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.642 | — | 6.992 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.769 | 29.821 | 15.009 | 1.217 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.101 | — | 5.176 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.923 | 201.638 | 0.022 | 0.460 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.102 | 441.333 | 7.802 | 17.044 | 1.6e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 12.932 | 348.211 | 5.593 | 16.044 | 1.5e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 6.228 | Not run on this backend | 7.950 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 6.550 | Not run on this backend | 5.752 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.322 | 169.923 | 8.151 | 14.530 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.949 | — | 6.414 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.039 | — | 7.094 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.892 | 274.017 | 22.881 | 1.431 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.636 | — | 6.669 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.852 | 1,017.393 | 0.065 | 1.679 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 53.605 | 1,719.056 | 7.869 | 29.172 | 1.9e-07 | 1.2e-07 | 291 |
| Parakeet par.nn.Module FP32 | 53.702 | 1,483.953 | 7.574 | 28.233 | 1.8e-07 | 1.3e-07 | 264 |
| Parakeet NumPy functional TF32 | 20.751 | Not run on this backend | 8.105 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 21.847 | Not run on this backend | 7.289 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.305 | 808.197 | 11.083 | 18.829 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.143 | — | 9.056 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.373 | — | 8.121 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.349 | 1,036.314 | 25.230 | 2.581 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.483 | — | 7.562 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.19/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.100 | 0.570 |
| Parakeet TF32 PTX | 5.931 | 14.610 |
| Parakeet TF32 NVRTC | 5.833 | 10.903 |
| Parakeet TF32 nvcc | 6.105 | 10.971 |
| torch.compile FP32 | 10.111 | 1.982 |
| torch.compile TF32 | 3.912 | 0.518 |
| torch.compile SDPA TF32 | 4.003 | 0.534 |
| JAX jit FP32 | 11.629 | 22.184 |
| JAX jit TF32 | 5.438 | 6.594 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.157 | 2,154.195 | 0.511 | 3.889 |
| Parakeet (2D comprehension) | 24.674 | 2,059.485 | 0.277 | 2.308 |
| PyTorch (CUDA eager) | 303.601 | — | 0.354 | — |
| PyTorch (CUDA torch.compile) | 16.299 | — | 74.398 | — |
| JAX (CUDA jit) | 25.534 | — | 4.291 | — |
| Numba (parallel) | — | 1,056.783 | — | 1.879 |
| PyTorch (shifted stencil) | — | 16,203.308 | — | 14.404 |
| JAX (jit shifted stencil) | — | 2,544.302 | — | 3.244 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.426 | 1,332.885 | 2.118 | 2.504 |
| Parakeet (online parfor, O(N) mem) | 856.202 | 1,849.337 | 1.291 | 2.610 |
| PyTorch (CUDA eager) | 46.497 | — | 0.231 | — |
| PyTorch (CUDA torch.compile) | 16.054 | — | 18.831 | — |
| JAX (CUDA jit) | 12.335 | — | 4.125 | — |
| SciPy (cdist + logsumexp) | — | 23,371.981 | — | 22.667 |
| Numba (parallel online) | — | 1,099.082 | — | 3.114 |
| PyTorch (cdist + logsumexp) | — | 2,702.627 | — | 2.809 |
| JAX (jit + logsumexp) | — | 1,272.306 | — | 1.436 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.692 | 722.807 | 0.230 | 0.953 |
| Parakeet (NumPy vectorized) | 10.052 | 735.718 | 0.478 | 1.257 |
| PyTorch (CUDA eager) | 873.587 | — | 0.874 | — |
| JAX (CUDA jit) | 34.722 | — | 0.158 | — |
| NumPy (vectorized RK4) | — | 33,534.452 | — | 32.445 |
| Numba (parallel) | — | 695.985 | — | 1.498 |
| PyTorch (vectorized RK4) | — | 9,805.315 | — | 8.297 |
| JAX (jit + fori_loop) | — | 5,309.700 | — | 5.502 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 818.682 | 1,001.036 | 1.386 | 1.450 |
| Parakeet (par.value_and_grad) | 67.854 | 3,243.362 | 0.713 | 3.883 |
| Parakeet (closed-form grad) | 67.750 | 2,659.604 | 0.602 | 3.290 |
| PyTorch (CUDA autograd) | 35.356 | — | 0.117 | — |
| JAX (CUDA jit + value_and_grad) | 31.163 | — | 0.350 | — |
| NumPy (vectorized GD) | — | 2,439.131 | — | 2.315 |
| Numba (parallel) | — | 130.579 | — | 1.568 |
| PyTorch (autograd GD) | — | 4,579.306 | — | 4.710 |
| JAX (jit + value_and_grad) | — | 3,178.854 | — | 3.016 |
| scikit-learn (L-BFGS solver) | — | 676.840 | — | 0.523 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.221 | 20.911 | 0.279 | 0.689 |
| JAX (sorted segment sum) | 6.639 | — | 0.144 | — |
| Parakeet (comprehension) | Not run on this backend | 16.753 | — | 0.288 |
| Parakeet (loop, 1T) | Not run on this backend | 20.182 | — | 0.334 |
| SciPy (scipy.sparse CSR) | — | 54.432 | — | 0.058 |
| Numba (parallel) | — | 15.038 | — | 1.028 |
| PyTorch (sparse CSR mm) | — | 20.757 | — | 0.045 |
| JAX (jit segment_sum) | — | 160.128 | — | 0.378 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.181 | 1.681 | 0.325 | 0.367 |
| JAX (batched anti-diagonals) | 3.894 | — | 0.131 | — |
| Parakeet (loop, 1T) | Not run on this backend | 33.777 | — | 0.315 |
| Numba (parallel) | — | 0.945 | — | 1.324 |
| NumPy (anti-diagonal batched) | — | 1,120.604 | — | 1.117 |
| PyTorch (anti-diagonal batched) | — | 198.963 | — | 0.245 |
| JAX (vmap + lax.scan) | — | 72.549 | — | 0.501 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.337 | 3.219 | 0.347 | 0.354 |
| JAX (jit + lax.scan) | 3.653 | 35.912 | 0.131 | 0.293 |
| NumPy (batched vectorized) | — | 427.318 | — | 0.486 |
| Numba (parallel) | — | 2.198 | — | 2.113 |
| PyTorch (batched vectorized) | — | 85.152 | — | 0.071 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.175 | 4.319 | 0.413 | 2.232 |
| Parakeet (par.map) | 0.178 | Not run on this backend | 0.251 | — |
| Parakeet (comprehension) | 0.173 | 4.444 | 0.226 | 0.221 |
| PyTorch (torch.compile) | 0.127 | — | 2.379 | — |
| PyTorch (eager) | 0.661 | — | 0.063 | — |
| JAX (jit) | 0.311 | — | 0.145 | — |
| Parakeet (par operators) | Not run on this backend | 4.325 | — | 0.224 |
| Parakeet (loop, 1T) | Not run on this backend | 4.359 | — | 0.211 |
| NumPy (broadcast) | — | 121.213 | — | 0.139 |
| Numba (parallel) | — | 2.382 | — | 1.039 |
| Numba (1T) | — | 95.392 | — | 0.356 |
| PyTorch (CPU) | — | 1,239.664 | — | 1.375 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.153 | Not run on this backend | 0.200 | — |
| Parakeet (comprehension) | 0.160 | 3.775 | 0.223 | 0.225 |
| JAX (jit) | 4.269 | — | 0.110 | — |
| Parakeet (par operators) | Not run on this backend | 3.849 | — | 0.232 |
| Parakeet (loop, 1T) | Not run on this backend | 96.979 | — | 0.283 |
| NumPy (vectorized) | — | 1,112.347 | — | 0.807 |
| Numba (parallel) | — | 6.776 | — | 0.683 |
| Numba (1T) | — | 91.502 | — | 0.308 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.379 | Not run on this backend | 0.428 | — |
| Parakeet (NumPy) | 0.382 | 1.085 | 0.399 | 0.245 |
| Parakeet (comprehension) | 0.383 | 1.183 | 0.403 | 0.253 |
| PyTorch (torch.compile) | 0.476 | — | 0.986 | — |
| JAX (jit) | 0.447 | — | 1.603 | — |
| Parakeet (par operators) | Not run on this backend | 1.237 | — | 0.252 |
| Parakeet (loop, 1T) | Not run on this backend | 21.943 | — | 0.324 |
| NumPy (broadcast) | — | 1,075.717 | — | 1.053 |
| Numba (parallel) | — | 1.944 | — | 0.582 |
| PyTorch (broadcast) | — | 346.837 | — | 0.354 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.488 | 7.040 | 0.317 | 0.380 |
| Parakeet (par.parfor) | 0.459 | Not run on this backend | 0.262 | — |
| Parakeet (comprehension) | 0.649 | 14.199 | 0.370 | 0.389 |
| PyTorch (torch.compile) | 0.274 | — | 2.711 | — |
| JAX (jit) | 2.067 | — | 0.077 | — |
| Parakeet (par operators) | Not run on this backend | 9.435 | — | 0.314 |
| Parakeet (loop, 1T) | Not run on this backend | 17.811 | — | 0.292 |
| NumPy (slicing) | — | 25.238 | — | 0.030 |
| Numba (parallel) | — | 1.906 | — | 0.553 |
| PyTorch (conv2d) | — | 45.913 | — | 0.083 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.341 | Not run on this backend | 0.404 | — |
| JAX (associative_scan) | 0.816 | — | 1.295 | — |
| Parakeet (parallel scan) | Not run on this backend | 17.393 | — | 0.280 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.382 | — | 0.413 |
| Parakeet (1T) | Not run on this backend | 32.368 | — | 0.225 |
| SciPy (lfilter) | — | 253.305 | — | 0.254 |
| Numba (1T) | — | 27.394 | — | 0.165 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.467 | 14.154 | 0.740 | 0.570 |
| Parakeet (comprehension) | 1.482 | 14.464 | 0.627 | 0.560 |
| PyTorch (torch.compile) | 0.355 | — | 1.680 | — |
| JAX (jit) | 0.850 | — | 0.398 | — |
| Parakeet (loop, 1T) | Not run on this backend | 87.457 | — | 0.440 |
| NumPy (matmul + add.at) | — | 128.686 | — | 0.131 |
| Numba (parallel) | — | 10.556 | — | 3.444 |
| PyTorch (cdist + scatter) | — | 275.345 | — | 0.267 |
| scikit-learn (KMeans, 1 iter) | — | 57.022 | — | 0.097 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.19/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.385 | Not run on this backend | 0.424 | — |
| Parakeet (Biotite sequences to score) | 15.963 | 4.692 | 0.582 | 0.593 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.952 | — | 0.369 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.395 | — | 0.586 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.748 | — | 0.636 |
| Biopython (C PairwiseAligner) | — | 16.390 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 25.803 | — | 0.027 |
| parasail (C SIMD) | — | 13.951 | — | 0.015 |
| Numba (parallel) | — | 0.498 | — | 1.407 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.835 | Not run on this backend | 0.684 | — |
| Parakeet (list[str] to result) | 3.988 | 2.118 | 0.520 | 0.359 |
| Parakeet (pandas Arrow strings to result) | 3.747 | 1.226 | 0.298 | 0.365 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.684 | — | 0.778 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.177 | — | 0.305 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.472 | — | 0.282 |
| edlib (C++ Myers) | — | 8.182 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.499 | — | 0.005 |
| Numba (parallel) | — | 0.161 | — | 2.579 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.296 | Not run on this backend | 1.359 | — |
| PyTorch (torch.compile float32) | 0.751 | — | 2.393 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 35.201 | — | 2.329 |
| Parakeet (tiled, 1T) | Not run on this backend | 63.380 | — | 0.481 |
| Parakeet (naive loop, 1T) | Not run on this backend | 63.151 | — | 0.246 |
| RDKit (C++ BulkTanimoto) | — | 331.273 | — | 0.322 |
| Numba (parallel) | — | 2.093 | — | 0.920 |
| SciPy (cdist jaccard) | — | 8,442.188 | — | 8.562 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.019 | Not run on this backend | 3.815 | — |
| Parakeet (comprehension) | 1.084 | Not run on this backend | 3.917 | — |
| Parakeet (Biotite atoms to result) | 1.608 | Not run on this backend | 3.733 | — |
| PyTorch (batched SVD) | 1.613 | 7.653 | 0.733 | 0.059 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.038 | — | 3.265 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.008 | — | 2.993 |
| Parakeet (naive loop, 1T) | Not run on this backend | 13.542 | — | 2.515 |
| NumPy (batched SVD) | — | 28.904 | — | 0.031 |
| Biotite (batched f32) | — | 36.443 | — | 0.037 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.121 | — | 3.219 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.355 | Not run on this backend | 0.233 | — |
| PyTorch (scatter_add) | 0.831 | — | 0.042 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 26.676 | — | 0.364 |
| Parakeet (scatter, 1T) | Not run on this backend | 27.355 | — | 0.254 |
| Parakeet (naive loop, 1T) | Not run on this backend | 23.133 | — | 0.238 |
| NumPy (6× bincount) | — | 36.557 | — | 0.043 |
| Numba (1T) | — | 8.764 | — | 0.294 |
| Numba (parallel) | — | 98.478 | — | 3.724 |
| PyTorch (scatter) | — | 30.357 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.118 | 1.922 | 0.544 | 0.449 |
| Parakeet (par.parfor) | 0.122 | 1.125 | 0.322 | 0.312 |
| Parakeet (NumPy) | 0.352 | 5.562 | 1.267 | 1.580 |
| Parakeet (Biotite atoms to result) | 1.510 | Not run on this backend | 3.719 | — |
| PyTorch (torch.compile) | 0.078 | — | 1.355 | — |
| JAX (jit) | 0.237 | — | 0.351 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.587 | — | 0.289 |
| NumPy (broadcast) | — | 37.548 | — | 0.045 |
| Biotite (dihedral) | — | 49.669 | — | 0.049 |
| Numba (parallel) | — | 0.403 | — | 1.080 |
| PyTorch (vectorized) | — | 14.270 | — | 0.033 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.466 | — | 4.636 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.445 | Not run on this backend | 0.385 | — |
| Parakeet (filter_pairs) | 2.864 | Not run on this backend | 0.443 | — |
| Parakeet (Biotite atoms to result) | 5.136 | 4.131 | 0.356 | 0.396 |
| PyTorch (cdist + nonzero) | 0.845 | — | 0.044 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.308 | — | 0.932 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.919 | — | 0.317 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.233 | — | 0.307 |
| Parakeet (loop, 1T) | Not run on this backend | 19.895 | — | 0.309 |
| SciPy (cKDTree.query_pairs) | — | 6.600 | — | 0.010 |
| Biotite (CellList) | — | 8.344 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.556 | — | 1.447 |
| SciPy (cdist full matrix) | — | 129.863 | — | 0.131 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 86.025 | 175.277 | 0.605 | 0.667 |
| Parakeet (FASTQ text pairs to result) | 130.875 | 203.488 | 0.614 | 0.670 |
| Parakeet (read comprehension) | Not run on this backend | 182.253 | — | 0.789 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 652.273 | — | 1.230 |
| Numba (parallel rolling) | — | 607.687 | — | 4.901 |
| Biotite (KmerAlphabet) | — | 6,361.193 | — | 11.462 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.850 | Not run on this backend | 0.754 | — |
| Parakeet (list[str] to result) | 7.550 | 3.379 | 0.239 | 0.228 |
| Parakeet (packed, multicore) | Not run on this backend | 1.216 | — | 0.708 |
| Parakeet (packed, 1T) | Not run on this backend | 9.965 | — | 0.602 |
| Numba (same unitig scoring, parallel) | — | 11.990 | — | 0.013 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 12.350 | Not run on this backend | 0.776 | — |
| Parakeet (list[str] to abundance) | 46.794 | 68.038 | 0.992 | 0.980 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 10.850 | — | 0.824 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 147.511 | — | 0.806 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.966 | — | 0.711 |
| Numba (parallel EC + EM) | — | 12.707 | — | 5.473 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.400 | 3.900 | 1.857 | 1.260 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.695 | — | 2.219 |
| Parakeet (1T) | Not run on this backend | 30.227 | — | 0.038 |
| Numba (parallel, 32T) | — | 12.188 | — | 14.810 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,359.789 | — | 2.247 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.348 | 1.669 | 0.797 | 0.812 |
| Parakeet (pandas, dense keys) | 1.368 | 2.321 | 0.405 | 1.127 |
| Parakeet (SeriesGroupBy .agg) | 1.367 | 2.407 | 0.275 | 0.651 |
| Parakeet (pandas, dynamic keys) | 9.035 | 3.541 | 0.780 | 1.250 |
| Parakeet (direct pd.DataFrame) | 9.277 | 21.982 | 0.539 | 1.221 |
| pandas (eager) | — | 27.972 | — | 0.043 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 40.102 | 96.772 | 0.906 | 1.741 |
| Parakeet (direct pd.DataFrame) | 44.709 | 89.767 | 0.788 | 1.774 |
| pandas (eager) | — | 64.952 | — | 0.058 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.712 | 26.685 | 0.598 | 1.492 |
| Parakeet (direct pd.DataFrame) | 18.311 | 29.764 | 0.560 | 1.009 |
| pandas (eager) | — | 10.111 | — | 0.019 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.035 | 2.212 | 0.306 | 0.471 |
| Parakeet (direct pd.DataFrame) | 1.627 | 3.922 | 0.200 | 0.376 |
| pandas (eager) | — | 5.784 | — | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.168 | 2.344 | 0.504 | 1.171 |
| Parakeet (direct pd.Series) | 6.359 | 2.677 | 0.378 | 0.762 |
| pandas (eager) | — | 25.921 | — | 0.040 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.771 | 5.981 | 0.500 | 0.659 |
| Parakeet (direct pd.Series) | 12.104 | 6.150 | 0.345 | 0.436 |
| pandas (eager) | — | 49.995 | — | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.136 | 1.979 | 0.311 | 0.544 |
| Parakeet (direct pd.Series Arrow) | 1.269 | 2.522 | 0.204 | 0.338 |
| pandas (eager, object str) | — | 20.419 | — | 0.027 |
| pandas (eager, pyarrow str) | — | 21.334 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.907 | 12.476 | 0.397 | 0.800 |
| Parakeet (direct pd.Series Float64) | 8.331 | 15.177 | 0.295 | 0.465 |
| pandas (eager) | — | 32.473 | — | 0.037 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.324 | 2.917 | 0.240 | 0.449 |
| Parakeet (direct pd.DataFrame) | 1.724 | 3.433 | 0.177 | 0.379 |
| pandas (eager) | — | 23.390 | — | 0.042 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.962 | 0.302 | 0.189 | 0.278 |
| Python class + NumPy (eager) | — | 1.793 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.609 | 2.475 | 0.162 | 0.216 |
| Parakeet (Alphabet LUT) | 1.666 | 1.075 | 0.160 | 0.216 |
| Parakeet (loop) | 1.159 | Not run on this backend | 0.166 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.538 | — | 0.256 |
| NumPy (broadcast) | — | 6.532 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.556 | 2.056 | 0.903 | 1.562 |
| pandas (eager) | — | 0.495 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.022 | 0.947 | 0.215 | 0.298 |
| pandas (eager) | — | 1.165 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.431 | 2.472 | 0.247 | 0.367 |
| pandas (eager) | — | 5.581 | — | 0.017 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.979 | 2.181 | 0.268 | 0.498 |
| pandas (eager) | — | 6.561 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.387 | 0.869 |
| Parakeet (comprehension) | 0.489 | 0.461 |
| Parakeet (par.* combinators) | 0.361 | 0.442 |
| Parakeet (par.map) | 0.456 | 0.457 |
| Parakeet (for loop) | 0.417 | 0.476 |
| Numba (parallel) | 0.058 | 1.331 |
| Faiss (IndexFlatL2) | 0.074 | 0.004 |
| SciPy (cKDTree) | 9.837 | 0.012 |
| scikit-learn (brute) | 1.373 | 0.026 |
| PyKeOps | 0.089 | 7.221 |
| PyTorch (cdist) | 257.300 | 0.293 |
| NumPy | 10.836 | 0.018 |
| JAX jit (blocked GEMM) | 0.651 | 0.232 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.026 | 0.462 |
| Parakeet (par.nn helpers) | 1.007 | 0.330 |
| Parakeet (comprehension) | 0.986 | 0.350 |
| Parakeet (par.* combinators) | 0.982 | 0.319 |
| Parakeet (for loop) | 0.946 | 0.323 |
| Numba (parallel) | 0.118 | 2.102 |
| PyKeOps | 0.197 | 6.896 |
| SciPy (cdist) | 1.864 | 0.013 |
| PyTorch (cdist) | 225.891 | 0.287 |
| NumPy | 11.371 | 0.013 |
| JAX jit (blocked GEMM) | 1.579 | 0.146 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.430 | 0.005 |
| Parakeet (comprehension) | 1.344 | 0.003 |
| Parakeet (par.* combinators) | 1.215 | 0.002 |
| Parakeet (par.map) | 1.331 | 0.003 |
| Parakeet (for loop) | 1.258 | 0.002 |
| Numba (parallel) | 3.166 | 0.004 |
| Faiss (IndexFlatL2) | 1.011 | 0.003 |
| SciPy (cKDTree) | 14.013 | 0.017 |
| scikit-learn (brute) | 20.791 | 0.021 |
| PyKeOps | 2.472 | 0.011 |
| PyTorch (cdist) | 232.572 | 0.253 |
| NumPy | 272.028 | 0.288 |
| JAX jit (blocked GEMM) | 5.238 | 0.106 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.350 | 0.007 |
| Parakeet (par.nn helpers) | 5.425 | 0.007 |
| Parakeet (comprehension) | 5.302 | 0.007 |
| Parakeet (par.* combinators) | 5.468 | 0.007 |
| Parakeet (for loop) | 4.828 | 0.006 |
| Numba (parallel) | 4.766 | 0.005 |
| PyKeOps | 4.870 | 0.007 |
| SciPy (cdist) | 93.527 | 0.094 |
| PyTorch (cdist) | 259.556 | 0.304 |
| NumPy | 323.082 | 0.369 |
| JAX jit (blocked GEMM) | 11.848 | 0.120 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.666 | 0.841 |
| Parakeet (par.nn helpers) | 1.599 | 0.840 |
| Parakeet (par.* combinators) | 1.544 | 0.867 |
| PyTorch SDPA | 612.038 | 0.606 |
| NumPy | 7.881 | 0.032 |
| JAX jit (causal SDPA) | 3.103 | 0.112 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.448 | 0.370 |
| Parakeet (par.nn helpers) | 1.405 | 0.369 |
| Parakeet (par.* combinators) | 1.342 | 0.413 |
| PyTorch (cross_entropy) | 0.390 | 0.004 |
| NumPy | 3.993 | 0.004 |
| JAX jit (blocked logsumexp) | 3.985 | 0.178 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.568 | 0.343 |
| Parakeet (comprehension) | 0.581 | 0.337 |
| Parakeet (NumPy broadcast) | 0.550 | 0.344 |
| Parakeet (for loop) | 0.528 | 0.330 |
| Numba (parallel) | 0.112 | 2.923 |
| Numba (serial) | 0.286 | 0.403 |
| PyTorch (scatter_add) | 0.481 | 0.002 |
| NumPy | 0.765 | 0.001 |
| JAX jit (segment sum) | 0.899 | 0.124 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.19 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`7c81af5e7d4c`](https://github.com/iskandr/parakeet/commit/7c81af5e7d4c5e76e60a26a405bd8291d4b9c4ad).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.19/benchmarks)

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
| Parakeet (planned) | 0.127 | 0.555 | 0.661 | 0.618 |
| Parakeet (source order) | 0.126 | 0.505 | 0.264 | 0.197 |
| JAX jit (factored) | 0.165 | 0.721 | 0.169 | 0.109 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.079 | 0.415 | 0.465 | 0.215 |
| Parakeet (source order) | 0.820 | 0.371 | 0.355 | 0.186 |
| JAX jit (factored) | 0.170 | 0.335 | 0.142 | 0.084 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.080 | 0.398 | 0.462 | 0.250 |
| Parakeet (source order) | 0.897 | 1.140 | 0.375 | 0.222 |
| JAX jit (factored) | 0.173 | 0.497 | 0.124 | 0.075 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.201 | 1.199 | 0.951 | 0.253 |
| Parakeet (separate projections) | 0.201 | 1.082 | 1.272 | 0.195 |
| JAX jit (factored) | 0.314 | 3.378 | 3.274 | 0.073 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.079 | Not run on this backend | 0.214 | — |
| Parakeet (NVRTC) | 0.077 | Not run on this backend | 0.075 | — |
| JAX jit | 0.169 | 0.812 | 0.071 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.323 | — | 0.363 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 3.794 | 0.719 | 0.974 |
| JAX jit (sorted segment reductions) | 0.458 | 6.423 | 0.304 | 0.519 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.382 | 2.132 | 0.302 | 0.317 |
| JAX jit (rolling hyperplane JVP) | 3.140 | 8.232 | 0.169 | 0.339 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.467 | 1.590 | 0.512 | 0.750 |
| JAX jit (rolling hyperplanes) | 2.665 | 4.487 | 0.172 | 0.379 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.796 | 1.409 | 0.423 | 0.677 |
| Parakeet (Arrow input) | 4.797 | 10.373 | 0.255 | 0.253 |
| pandas Categorical | — | 0.076 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.078 | 2.318 | 0.181 | 0.206 |
| JAX jit (static dictionary) | 0.192 | 0.440 | 0.070 | 0.127 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.110 | 0.843 | 0.363 | 0.622 |
| JAX jit (packed gather) | 0.169 | 1.058 | 0.085 | 0.126 |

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
| Parakeet | 0.254 | 1.672 | 1.889 | 0.293 |
| PyTorch matmul | 0.026 | 85.160 | 0.151 | 0.082 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 2.494 | 1.271 | 0.290 |
| PyTorch matmul | 0.029 | 8.515 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.265 | 0.917 | 1.745 | 0.292 |
| PyTorch matmul | 0.022 | 81.884 | 0.122 | 0.082 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 1.497 | 1.156 | 0.309 |
| PyTorch matmul | 0.028 | 9.543 | 0.000 | 0.011 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.876 | 3.379 | 0.005 | 0.528 |
| PyTorch eager | 0.225 | 13.128 | 0.001 | 0.005 |
| torch.compile | 0.212 | 0.590 | 1.131 | 2.727 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.912 | 240.326 | 5.468 | 11.918 |
| PyTorch eager | 3.303 | 49.738 | 0.004 | 0.060 |
| torch.compile | 1.562 | 36.984 | 3.378 | 6.059 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.297 | 2.912 | 2.322 | 1.004 |
| PyTorch eager | 0.047 | 0.396 | 0.126 | 0.032 |
| torch.compile | 0.055 | 0.261 | 3.044 | 6.758 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.337 | 2.348 | 2.643 | 0.926 |
| xarray with CuPy | 0.399 | — | 0.222 | — |
| xarray with NumPy | — | 3.885 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.758 | 1.862 | 0.529 | 2.010 |
| xarray with CuPy | 0.646 | — | 0.109 | — |
| xarray with NumPy | — | 10.995 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.192 | 2.629 | 0.371 | 0.378 |
| CuPy sparse | 0.391 | — | 7.631 | — |
| SciPy sparse | — | 8.307 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.304 | 1.967 | 0.414 | 0.416 |
| CuPy | 1.066 | — | 5.081 | — |
| Parakeet (Arrow batch to result) | 1.521 | 2.434 | 0.003 | 0.003 |
| NumPy | — | 0.571 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.078 | 19.095 | 3.079 | 1.091 |
| CuPy | 0.612 | — | 0.925 | — |
| NumPy | — | 4.294 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.196 | 0.672 | 1.477 | 1.202 |
| CuPy | 0.543 | — | 1.546 | — |
| NumPy | — | 11.170 | — | 0.010 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.275 | 0.870 | 0.506 | 0.678 |
| CuPy | 0.279 | — | 0.907 | — |
| NumPy | — | 0.818 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.121 | 0.961 | 1.060 | 0.548 |
| CuPy | 0.174 | — | 0.244 | — |
| NumPy | — | 0.530 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.289 | 1.789 | 0.673 | 0.924 |
| CuPy | 0.489 | — | 0.080 | — |
| NumPy | — | 1.498 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.116 | 0.514 | 0.774 | 0.301 |
| CuPy | 0.067 | — | 0.229 | — |
| NumPy | — | 0.406 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.165 | 0.176 | 0.194 | 0.208 |
| RDKit bulk (CPU) | 0.021 | 0.029 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.347 | 10.486 | 0.008 | 0.011 |
| RDKit parse and bulk (CPU) | 4.087 | 6.685 | 0.004 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.19/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.843 | 0.500 | 0.704 |
| JAX ragged_dot | 0.266 | 6.529 | 2.546 | 0.197 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.132 | 0.610 | 0.200 | 0.260 |
| CuPy | 0.236 | — | 0.541 | — |
| NumPy | — | 1.913 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.100 | 0.415 | 0.188 | 0.226 |
| CuPy | 0.138 | — | 0.158 | — |
| NumPy | — | 1.242 | — | 0.002 |

<!-- end measurements -->
