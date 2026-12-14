# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.22 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.22) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.568 | 412.243 | 1.335 | 1.329 |
| Parakeet (comprehension) | 29.535 | 425.236 | 0.312 | 0.773 |
| Parakeet (par.* combinators) | 31.436 | 349.999 | 0.796 | 0.725 |
| Parakeet (par.map) | 29.631 | 424.680 | 0.294 | 0.804 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.495 | — | 0.233 | — |
| torch.compile | 17.898 | — | 5.984 | — |
| torch.compile (broadcast) | 75.108 | — | 6.836 | — |
| JAX jit | 130.364 | — | 0.366 | — |
| JAX jit (blocked GEMM) | 26.387 | 712.210 | 2.526 | 0.798 |
| Faiss (IndexFlatL2) | 18.132 | 1,305.474 | 0.091 | 1.347 |
| PyKeOps | 43.042 | 1,196.530 | 0.178 | 7.533 |
| Numba (parallel) | — | 1,627.339 | — | 2.915 |
| SciPy (cKDTree) | — | 2,645.212 | — | 3.128 |
| scikit-learn (brute) | — | 10,460.697 | — | 10.316 |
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
| Parakeet (NumPy style) · untiled | 7.467 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.517 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.564 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.557 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.213 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.591 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.363 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.624 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.797 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.430 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.119 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.789 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.443 | 2,568.448 | 2.018 | 3.223 |
| Parakeet (par.nn helpers) | 68.236 | 2,597.536 | 0.367 | 2.773 |
| Parakeet (comprehension) | 68.590 | 2,470.631 | 1.063 | 2.919 |
| Parakeet (par.* combinators) | 68.384 | 2,591.379 | 0.363 | 2.688 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.774 | — | 0.090 | — |
| torch.compile | 34.914 | — | 4.012 | — |
| torch.compile (broadcast) | 92.510 | — | 3.358 | — |
| JAX jit | 148.200 | — | 7.429 | — |
| JAX jit (blocked GEMM) | 48.842 | 4,891.681 | 1.623 | 5.787 |
| PyKeOps | 46.953 | 2,507.230 | 0.143 | 9.319 |
| Numba (parallel) | — | 2,519.262 | — | 4.708 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.914 | 538.810 | 3.011 | 1.248 |
| Parakeet (par.nn helpers) | 19.913 | 552.084 | 0.265 | 1.247 |
| Parakeet (par.* combinators) | 17.546 | 581.765 | 2.922 | 1.456 |
| CuPy | 122.749 | — | 5.257 | — |
| PyTorch SDPA | 12.991 | 100,588.382 | 0.071 | 102.815 |
| torch.compile | 13.068 | — | 0.117 | — |
| JAX jit | 22.541 | — | 3.317 | — |
| JAX jit (causal SDPA) | 22.390 | 1,885.951 | 0.541 | 2.009 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.729 | 13.152 | 0.467 | 0.307 |
| Parakeet (comprehension) | 13.392 | 15.788 | 0.390 | 0.311 |
| Parakeet (NumPy broadcast) | 13.411 | 19.177 | 0.305 | 0.309 |
| Parakeet (for loop) | 13.479 | 22.643 | 0.339 | 0.306 |
| CuPy | 26.369 | — | 0.986 | — |
| PyTorch (scatter_add) | 26.370 | 62.261 | 0.067 | 0.063 |
| torch.compile | 13.226 | — | 1.008 | — |
| JAX jit | 13.514 | — | 0.182 | — |
| JAX jit (segment sum) | 25.468 | 58.435 | 0.163 | 0.153 |
| Numba (parallel) | — | 5.245 | — | 2.588 |
| Numba (serial) | — | 40.951 | — | 0.383 |
| NumPy | — | 111.015 | — | 0.117 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 111.255 | Not run on this backend | 1.563 | — |
| Parakeet (BFS->DFS, CUDA) | 119.807 | Not run on this backend | 1.268 | — |
| XGBoost (CUDA hist, 1 tree) | 19.321 | — | 0.081 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.677 | — | 0.947 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 13.864 | — | 1.107 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 24.396 | — | 1.101 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 14.618 | — | 1.411 |
| scikit-learn (HistGB) | — | 70.402 | — | 0.104 |
| LightGBM (1 tree) | — | 4.184 | — | 0.035 |
| XGBoost (hist, 1 tree) | — | 2.981 | — | 0.014 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 68.807 | Not run on this backend | 0.071 | — |
| Parakeet (BFS->DFS, CUDA) | 76.246 | Not run on this backend | 0.085 | — |
| XGBoost (CUDA hist, 1 tree) | 5.374 | — | 0.020 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.085 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.139 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.352 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.326 | — | 0.006 |
| scikit-learn (HistGB) | — | 54.276 | — | 0.068 |
| LightGBM (1 tree) | — | 6.202 | — | 0.026 |
| XGBoost (hist, 1 tree) | — | 2.493 | — | 0.051 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.676 | 2,729.833 | 2.066 | 2.817 |
| Parakeet (par.nn helpers) | 37.635 | 2,651.738 | 0.257 | 3.059 |
| Parakeet (par.* combinators) | 37.544 | 2,804.682 | 0.603 | 3.117 |
| CuPy | 74.838 | — | 0.641 | — |
| PyTorch (cross_entropy) | 21.352 | 834.555 | 0.022 | 0.924 |
| torch.compile | 12.569 | — | 1.922 | — |
| JAX jit | 16.759 | — | 4.900 | — |
| JAX jit (blocked logsumexp) | 21.747 | 1,753.389 | 0.936 | 1.834 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.284 | 21.105 | 0.457 | 0.147 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.300 | 34.039 | 8.500 | 9.378 | 4.9e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.284 | 30.520 | 5.204 | 8.361 | 4.4e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 2.361 | Not run on this backend | 11.034 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 1.954 | Not run on this backend | 7.047 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 3.180 | 55.890 | 11.992 | 24.680 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 3.225 | — | 4.901 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 3.302 | — | 8.331 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.216 | 23.332 | 19.197 | 1.217 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.936 | — | 6.175 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.161 | 197.499 | 0.064 | 0.493 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.173 | 392.561 | 8.755 | 16.089 | 1.6e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 12.170 | 329.776 | 6.486 | 14.313 | 1.6e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 6.110 | Not run on this backend | 9.286 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 5.903 | Not run on this backend | 6.755 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.283 | 273.190 | 10.053 | 13.149 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.948 | — | 7.872 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.301 | — | 8.485 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.851 | 227.150 | 27.122 | 1.240 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.918 | — | 7.729 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.671 | 1,090.810 | 0.075 | 1.506 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 57.331 | 1,699.498 | 9.137 | 28.485 | 1.6e-07 | 1.2e-07 | 267 |
| Parakeet par.nn.Module FP32 | 52.693 | 1,630.474 | 8.930 | 27.934 | 1.7e-07 | 1.3e-07 | 240 |
| Parakeet NumPy functional TF32 | 19.974 | Not run on this backend | 9.296 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 22.468 | Not run on this backend | 8.840 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.108 | 815.014 | 14.115 | 18.779 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.328 | — | 10.942 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.605 | — | 10.719 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 43.686 | 1,094.921 | 31.095 | 2.482 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.807 | — | 8.640 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.22/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.952 | 0.498 |
| Parakeet TF32 PTX | 6.243 | 16.403 |
| Parakeet TF32 NVRTC | 6.506 | 12.654 |
| Parakeet TF32 nvcc | 6.723 | 12.590 |
| torch.compile FP32 | 9.962 | 1.730 |
| torch.compile TF32 | 5.027 | 0.619 |
| torch.compile SDPA TF32 | 5.247 | 0.572 |
| JAX jit FP32 | 10.929 | 30.600 |
| JAX jit TF32 | 5.540 | 7.823 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.855 | 2,162.779 | 0.555 | 3.730 |
| Parakeet (2D comprehension) | 24.681 | 2,095.542 | 0.317 | 2.360 |
| PyTorch (CUDA eager) | 301.433 | — | 0.350 | — |
| PyTorch (CUDA torch.compile) | 19.884 | — | 105.010 | — |
| JAX (CUDA jit) | 28.510 | — | 5.675 | — |
| Numba (parallel) | — | 1,053.481 | — | 2.038 |
| PyTorch (shifted stencil) | — | 14,162.759 | — | 13.621 |
| JAX (jit shifted stencil) | — | 2,035.957 | — | 3.201 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.436 | 1,253.134 | 2.410 | 2.068 |
| Parakeet (online parfor, O(N) mem) | 853.879 | 1,742.428 | 1.360 | 2.428 |
| PyTorch (CUDA eager) | 46.348 | — | 0.292 | — |
| PyTorch (CUDA torch.compile) | 16.215 | — | 24.652 | — |
| JAX (CUDA jit) | 12.304 | — | 3.879 | — |
| SciPy (cdist + logsumexp) | — | 22,262.893 | — | 22.066 |
| Numba (parallel online) | — | 1,031.386 | — | 2.978 |
| PyTorch (cdist + logsumexp) | — | 2,572.562 | — | 2.636 |
| JAX (jit + logsumexp) | — | 1,169.487 | — | 1.333 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.899 | 632.123 | 0.283 | 0.813 |
| Parakeet (NumPy vectorized) | 11.986 | 663.457 | 0.581 | 1.091 |
| PyTorch (CUDA eager) | 869.133 | — | 0.869 | — |
| JAX (CUDA jit) | 34.709 | — | 0.213 | — |
| NumPy (vectorized RK4) | — | 27,391.534 | — | 28.433 |
| Numba (parallel) | — | 630.336 | — | 1.203 |
| PyTorch (vectorized RK4) | — | 9,319.853 | — | 8.527 |
| JAX (jit + fori_loop) | — | 5,228.785 | — | 5.621 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 813.405 | 961.992 | 1.473 | 1.406 |
| Parakeet (par.value_and_grad) | 67.317 | 3,004.632 | 0.834 | 3.534 |
| Parakeet (closed-form grad) | 67.836 | 2,573.659 | 0.666 | 3.342 |
| PyTorch (CUDA autograd) | 34.928 | — | 0.124 | — |
| JAX (CUDA jit + value_and_grad) | 31.271 | — | 0.480 | — |
| NumPy (vectorized GD) | — | 2,123.678 | — | 2.058 |
| Numba (parallel) | — | 120.831 | — | 1.480 |
| PyTorch (autograd GD) | — | 5,728.156 | — | 5.684 |
| JAX (jit + value_and_grad) | — | 3,943.187 | — | 4.715 |
| scikit-learn (L-BFGS solver) | — | 650.050 | — | 0.362 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.309 | 16.600 | 0.328 | 0.666 |
| JAX (sorted segment sum) | 6.566 | — | 0.205 | — |
| Parakeet (comprehension) | Not run on this backend | 14.264 | — | 0.273 |
| Parakeet (loop, 1T) | Not run on this backend | 17.944 | — | 0.307 |
| SciPy (scipy.sparse CSR) | — | 54.686 | — | 0.055 |
| Numba (parallel) | — | 13.998 | — | 1.006 |
| PyTorch (sparse CSR mm) | — | 19.626 | — | 0.032 |
| JAX (jit segment_sum) | — | 156.387 | — | 0.378 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.093 | 1.554 | 0.357 | 0.273 |
| JAX (batched anti-diagonals) | 4.205 | — | 0.148 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.460 | — | 0.259 |
| Numba (parallel) | — | 0.899 | — | 1.036 |
| NumPy (anti-diagonal batched) | — | 1,028.368 | — | 1.054 |
| PyTorch (anti-diagonal batched) | — | 152.223 | — | 0.150 |
| JAX (vmap + lax.scan) | — | 57.560 | — | 0.421 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.630 | 2.727 | 0.388 | 0.282 |
| JAX (jit + lax.scan) | 2.892 | 32.274 | 0.146 | 0.223 |
| NumPy (batched vectorized) | — | 378.579 | — | 0.379 |
| Numba (parallel) | — | 2.291 | — | 1.693 |
| PyTorch (batched vectorized) | — | 64.875 | — | 0.066 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.207 | 4.135 | 0.465 | 2.237 |
| Parakeet (par.map) | 0.214 | Not run on this backend | 0.255 | — |
| Parakeet (comprehension) | 0.209 | 4.039 | 0.242 | 0.232 |
| PyTorch (torch.compile) | 0.136 | — | 2.700 | — |
| PyTorch (eager) | 0.659 | — | 0.053 | — |
| JAX (jit) | 0.283 | — | 0.158 | — |
| Parakeet (par operators) | Not run on this backend | 3.745 | — | 0.230 |
| Parakeet (loop, 1T) | Not run on this backend | 3.808 | — | 0.210 |
| NumPy (broadcast) | — | 115.382 | — | 0.125 |
| Numba (parallel) | — | 2.153 | — | 1.008 |
| Numba (1T) | — | 94.384 | — | 0.376 |
| PyTorch (CPU) | — | 1,114.755 | — | 1.304 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.168 | Not run on this backend | 0.212 | — |
| Parakeet (comprehension) | 0.173 | 3.706 | 0.253 | 0.212 |
| JAX (jit) | 4.165 | — | 0.132 | — |
| Parakeet (par operators) | Not run on this backend | 3.858 | — | 0.203 |
| Parakeet (loop, 1T) | Not run on this backend | 95.374 | — | 0.266 |
| NumPy (vectorized) | — | 983.777 | — | 0.677 |
| Numba (parallel) | — | 6.679 | — | 0.695 |
| Numba (1T) | — | 87.755 | — | 0.305 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.389 | Not run on this backend | 0.465 | — |
| Parakeet (NumPy) | 0.398 | 1.062 | 0.428 | 0.228 |
| Parakeet (comprehension) | 0.399 | 1.040 | 0.443 | 0.236 |
| PyTorch (torch.compile) | 0.487 | — | 1.107 | — |
| JAX (jit) | 0.411 | — | 1.754 | — |
| Parakeet (par operators) | Not run on this backend | 1.109 | — | 0.234 |
| Parakeet (loop, 1T) | Not run on this backend | 21.175 | — | 0.322 |
| NumPy (broadcast) | — | 1,029.237 | — | 1.024 |
| Numba (parallel) | — | 1.929 | — | 0.566 |
| PyTorch (broadcast) | — | 291.105 | — | 0.276 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.505 | 6.974 | 0.354 | 0.369 |
| Parakeet (par.parfor) | 0.489 | Not run on this backend | 0.284 | — |
| Parakeet (comprehension) | 0.669 | 13.440 | 0.404 | 0.381 |
| PyTorch (torch.compile) | 0.286 | — | 3.456 | — |
| JAX (jit) | 2.103 | — | 0.127 | — |
| Parakeet (par operators) | Not run on this backend | 9.680 | — | 0.311 |
| Parakeet (loop, 1T) | Not run on this backend | 19.263 | — | 0.323 |
| NumPy (slicing) | — | 31.977 | — | 0.030 |
| Numba (parallel) | — | 1.942 | — | 0.590 |
| PyTorch (conv2d) | — | 45.772 | — | 0.070 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.391 | Not run on this backend | 0.404 | — |
| JAX (associative_scan) | 0.806 | — | 1.422 | — |
| Parakeet (parallel scan) | Not run on this backend | 16.095 | — | 0.286 |
| Parakeet (SciPy lfilter) | Not run on this backend | 16.764 | — | 0.353 |
| Parakeet (1T) | Not run on this backend | 34.830 | — | 0.222 |
| SciPy (lfilter) | — | 69.184 | — | 0.070 |
| Numba (1T) | — | 27.171 | — | 0.156 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.502 | 12.906 | 0.829 | 0.563 |
| Parakeet (comprehension) | 1.480 | 13.826 | 0.722 | 0.544 |
| PyTorch (torch.compile) | 0.440 | — | 1.983 | — |
| JAX (jit) | 0.857 | — | 0.469 | — |
| Parakeet (loop, 1T) | Not run on this backend | 91.172 | — | 0.432 |
| NumPy (matmul + add.at) | — | 127.990 | — | 0.133 |
| Numba (parallel) | — | 10.176 | — | 3.397 |
| PyTorch (cdist + scatter) | — | 249.478 | — | 0.268 |
| scikit-learn (KMeans, 1 iter) | — | 48.041 | — | 0.095 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.22/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.284 | Not run on this backend | 0.484 | — |
| Parakeet (Biotite sequences to score) | 15.306 | 4.044 | 0.655 | 0.545 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.871 | — | 0.350 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.484 | — | 0.564 |
| Parakeet (traceback, 1T) | Not run on this backend | 44.943 | — | 0.656 |
| Biopython (C PairwiseAligner) | — | 17.075 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 27.192 | — | 0.029 |
| parasail (C SIMD) | — | 13.506 | — | 0.015 |
| Numba (parallel) | — | 0.383 | — | 1.376 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.195 | Not run on this backend | 0.767 | — |
| Parakeet (list[str] to result) | 4.399 | 1.862 | 0.625 | 0.346 |
| Parakeet (pandas Arrow strings to result) | 5.158 | 1.194 | 0.326 | 0.360 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.605 | — | 0.747 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.278 | — | 0.292 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.186 | — | 0.258 |
| edlib (C++ Myers) | — | 7.704 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.365 | — | 0.005 |
| Numba (parallel) | — | 0.153 | — | 2.646 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.308 | Not run on this backend | 1.515 | — |
| PyTorch (torch.compile float32) | 0.758 | — | 2.375 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 33.881 | — | 2.315 |
| Parakeet (tiled, 1T) | Not run on this backend | 60.735 | — | 0.479 |
| Parakeet (naive loop, 1T) | Not run on this backend | 64.009 | — | 0.252 |
| RDKit (C++ BulkTanimoto) | — | 329.708 | — | 0.327 |
| Numba (parallel) | — | 2.023 | — | 0.876 |
| SciPy (cdist jaccard) | — | 8,123.787 | — | 8.398 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.844 | Not run on this backend | 4.158 | — |
| Parakeet (comprehension) | 0.863 | Not run on this backend | 4.214 | — |
| Parakeet (Biotite atoms to result) | 1.722 | Not run on this backend | 3.965 | — |
| PyTorch (batched SVD) | 1.790 | 7.164 | 0.737 | 0.040 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.006 | — | 3.129 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.892 | — | 2.763 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.490 | — | 2.297 |
| NumPy (batched SVD) | — | 27.526 | — | 0.029 |
| Biotite (batched f32) | — | 27.936 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.229 | — | 2.870 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.381 | Not run on this backend | 0.263 | — |
| PyTorch (scatter_add) | 0.858 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 24.438 | — | 0.340 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.323 | — | 0.239 |
| Parakeet (naive loop, 1T) | Not run on this backend | 20.280 | — | 0.232 |
| NumPy (6× bincount) | — | 34.846 | — | 0.044 |
| Numba (1T) | — | 7.651 | — | 0.271 |
| Numba (parallel) | — | 80.148 | — | 3.459 |
| PyTorch (scatter) | — | 28.114 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.167 | 1.991 | 0.593 | 0.430 |
| Parakeet (par.parfor) | 0.157 | 1.149 | 0.358 | 0.299 |
| Parakeet (NumPy) | 0.361 | 5.984 | 1.377 | 1.614 |
| Parakeet (Biotite atoms to result) | 1.534 | Not run on this backend | 4.275 | — |
| PyTorch (torch.compile) | 0.084 | — | 1.632 | — |
| JAX (jit) | 0.250 | — | 0.394 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.689 | — | 0.299 |
| NumPy (broadcast) | — | 39.249 | — | 0.051 |
| Biotite (dihedral) | — | 45.820 | — | 0.045 |
| Numba (parallel) | — | 0.396 | — | 1.034 |
| PyTorch (vectorized) | — | 10.816 | — | 0.012 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.124 | — | 4.342 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.603 | Not run on this backend | 0.413 | — |
| Parakeet (filter_pairs) | 3.971 | Not run on this backend | 0.481 | — |
| Parakeet (Biotite atoms to result) | 5.339 | 4.055 | 0.372 | 0.330 |
| PyTorch (cdist + nonzero) | 0.880 | — | 0.036 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.423 | — | 0.889 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.843 | — | 0.308 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.629 | — | 0.280 |
| Parakeet (loop, 1T) | Not run on this backend | 19.248 | — | 0.290 |
| SciPy (cKDTree.query_pairs) | — | 6.323 | — | 0.006 |
| Biotite (CellList) | — | 8.473 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.523 | — | 1.417 |
| SciPy (cdist full matrix) | — | 119.519 | — | 0.127 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 133.216 | 165.239 | 0.702 | 0.617 |
| Parakeet (FASTQ text pairs to result) | 197.878 | 178.048 | 0.707 | 0.559 |
| Parakeet (read comprehension) | Not run on this backend | 132.998 | — | 0.664 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 259.552 | — | 0.666 |
| Numba (parallel rolling) | — | 565.913 | — | 4.155 |
| Biotite (KmerAlphabet) | — | 6,754.849 | — | 9.745 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.767 | Not run on this backend | 0.850 | — |
| Parakeet (list[str] to result) | 7.663 | 3.971 | 0.269 | 0.226 |
| Parakeet (packed, multicore) | Not run on this backend | 1.013 | — | 0.695 |
| Parakeet (packed, 1T) | Not run on this backend | 10.288 | — | 0.577 |
| Numba (same unitig scoring, parallel) | — | 0.303 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.479 | Not run on this backend | 0.879 | — |
| Parakeet (list[str] to abundance) | 56.579 | 54.250 | 1.211 | 0.926 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 8.930 | — | 0.742 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 136.885 | — | 0.720 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.125 | — | 0.729 |
| Numba (parallel EC + EM) | — | 11.053 | — | 4.727 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.504 | 3.673 | 2.168 | 1.205 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.752 | — | 1.864 |
| Parakeet (1T) | Not run on this backend | 24.982 | — | 0.032 |
| Numba (parallel, 32T) | — | 11.727 | — | 12.835 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,087.328 | — | 2.091 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.361 | 1.542 | 0.894 | 0.711 |
| Parakeet (pandas, dense keys) | 1.416 | 1.648 | 0.478 | 1.057 |
| Parakeet (SeriesGroupBy .agg) | 1.348 | 1.831 | 0.336 | 0.570 |
| Parakeet (pandas, dynamic keys) | 9.831 | 2.558 | 0.866 | 1.146 |
| Parakeet (direct pd.DataFrame) | 10.031 | 16.249 | 0.591 | 1.165 |
| pandas (eager) | — | 27.757 | — | 0.036 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 52.358 | 65.301 | 1.021 | 1.568 |
| Parakeet (direct pd.DataFrame) | 56.090 | 65.175 | 0.867 | 1.520 |
| pandas (eager) | — | 43.801 | — | 0.041 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.401 | 18.273 | 0.668 | 1.270 |
| Parakeet (direct pd.DataFrame) | 22.407 | 23.469 | 0.605 | 0.847 |
| pandas (eager) | — | 9.243 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.023 | 1.680 | 0.345 | 0.391 |
| Parakeet (direct pd.DataFrame) | 1.804 | 2.950 | 0.233 | 0.298 |
| pandas (eager) | — | 4.940 | — | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.270 | 2.100 | 0.593 | 0.941 |
| Parakeet (direct pd.Series) | 7.992 | 2.305 | 0.428 | 0.665 |
| pandas (eager) | — | 22.042 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.774 | 5.046 | 0.544 | 0.554 |
| Parakeet (direct pd.Series) | 11.426 | 5.429 | 0.382 | 0.376 |
| pandas (eager) | — | 45.727 | — | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.127 | 1.724 | 0.325 | 0.492 |
| Parakeet (direct pd.Series Arrow) | 1.535 | 1.875 | 0.221 | 0.286 |
| pandas (eager, object str) | — | 18.467 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 18.212 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.898 | 8.362 | 0.431 | 0.676 |
| Parakeet (direct pd.Series Float64) | 13.952 | 10.531 | 0.328 | 0.412 |
| pandas (eager) | — | 28.359 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.270 | 2.560 | 0.264 | 0.374 |
| Parakeet (direct pd.DataFrame) | 1.648 | 2.989 | 0.192 | 0.317 |
| pandas (eager) | — | 24.652 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.941 | 0.289 | 0.204 | 0.225 |
| Python class + NumPy (eager) | — | 1.322 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.581 | 2.360 | 0.176 | 0.181 |
| Parakeet (Alphabet LUT) | 1.620 | 0.899 | 0.171 | 0.173 |
| Parakeet (loop) | 1.122 | Not run on this backend | 0.181 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.397 | — | 0.223 |
| NumPy (broadcast) | — | 13.258 | — | 0.015 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.267 | 1.376 | 1.003 | 1.316 |
| pandas (eager) | — | 0.400 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.095 | 0.864 | 0.241 | 0.256 |
| pandas (eager) | — | 1.065 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.442 | 2.057 | 0.268 | 0.360 |
| pandas (eager) | — | 4.410 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.087 | 1.555 | 0.305 | 0.450 |
| pandas (eager) | — | 5.978 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.380 | 0.815 |
| Parakeet (comprehension) | 0.344 | 0.396 |
| Parakeet (par.* combinators) | 0.356 | 0.412 |
| Parakeet (par.map) | 0.447 | 0.410 |
| Parakeet (for loop) | 0.391 | 0.422 |
| Numba (parallel) | 0.052 | 1.079 |
| Faiss (IndexFlatL2) | 0.120 | 0.011 |
| SciPy (cKDTree) | 9.536 | 0.011 |
| scikit-learn (brute) | 1.154 | 0.025 |
| PyKeOps | 0.091 | 6.372 |
| PyTorch (cdist) | 226.950 | 0.311 |
| NumPy | 9.261 | 0.019 |
| JAX jit (blocked GEMM) | 0.581 | 0.232 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.087 | 0.403 |
| Parakeet (par.nn helpers) | 0.999 | 0.282 |
| Parakeet (comprehension) | 1.014 | 0.318 |
| Parakeet (par.* combinators) | 1.087 | 0.275 |
| Parakeet (for loop) | 0.866 | 0.288 |
| Numba (parallel) | 0.156 | 1.827 |
| PyKeOps | 0.247 | 6.336 |
| SciPy (cdist) | 1.480 | 0.009 |
| PyTorch (cdist) | 187.412 | 0.207 |
| NumPy | 10.251 | 0.012 |
| JAX jit (blocked GEMM) | 1.002 | 0.102 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.368 | 0.005 |
| Parakeet (comprehension) | 1.487 | 0.004 |
| Parakeet (par.* combinators) | 1.304 | 0.003 |
| Parakeet (par.map) | 1.270 | 0.002 |
| Parakeet (for loop) | 1.139 | 0.002 |
| Numba (parallel) | 2.829 | 0.003 |
| Faiss (IndexFlatL2) | 0.861 | 0.009 |
| SciPy (cKDTree) | 12.251 | 0.015 |
| scikit-learn (brute) | 18.378 | 0.022 |
| PyKeOps | 2.172 | 0.007 |
| PyTorch (cdist) | 196.570 | 0.204 |
| NumPy | 259.064 | 0.267 |
| JAX jit (blocked GEMM) | 4.859 | 0.090 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.991 | 0.008 |
| Parakeet (par.nn helpers) | 4.941 | 0.006 |
| Parakeet (comprehension) | 4.909 | 0.006 |
| Parakeet (par.* combinators) | 4.961 | 0.006 |
| Parakeet (for loop) | 4.190 | 0.006 |
| Numba (parallel) | 4.135 | 0.005 |
| PyKeOps | 4.427 | 0.006 |
| SciPy (cdist) | 84.829 | 0.083 |
| PyTorch (cdist) | 220.176 | 0.284 |
| NumPy | 293.867 | 0.373 |
| JAX jit (blocked GEMM) | 9.392 | 0.118 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.307 | 0.721 |
| Parakeet (par.nn helpers) | 1.292 | 0.689 |
| Parakeet (par.* combinators) | 1.278 | 0.802 |
| PyTorch SDPA | 521.167 | 0.588 |
| NumPy | 6.154 | 0.019 |
| JAX jit (causal SDPA) | 2.545 | 0.099 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.304 | 0.357 |
| Parakeet (par.nn helpers) | 1.330 | 0.356 |
| Parakeet (par.* combinators) | 1.791 | 0.446 |
| PyTorch (cross_entropy) | 3.136 | 0.026 |
| NumPy | 3.502 | 0.004 |
| JAX jit (blocked logsumexp) | 3.152 | 0.156 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.471 | 0.312 |
| Parakeet (comprehension) | 0.411 | 0.307 |
| Parakeet (NumPy broadcast) | 0.418 | 0.302 |
| Parakeet (for loop) | 0.471 | 0.294 |
| Numba (parallel) | 0.135 | 2.876 |
| Numba (serial) | 0.268 | 0.374 |
| PyTorch (scatter_add) | 0.478 | 0.003 |
| NumPy | 0.722 | 0.001 |
| JAX jit (segment sum) | 0.612 | 0.106 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.22 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`df7ba07332cc`](https://github.com/iskandr/parakeet/commit/df7ba07332cc736d6d9543801590d965d9ed8fdb).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.22/benchmarks)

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
| Parakeet (planned) | 0.139 | 0.508 | 0.733 | 0.612 |
| Parakeet (source order) | 0.138 | 0.511 | 0.296 | 0.191 |
| JAX jit (factored) | 0.216 | 0.621 | 0.190 | 0.134 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.096 | 0.141 | 0.504 | 0.208 |
| Parakeet (source order) | 0.830 | 0.428 | 0.389 | 0.184 |
| JAX jit (factored) | 0.139 | 0.225 | 0.160 | 0.082 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.094 | 0.314 | 0.505 | 0.217 |
| Parakeet (source order) | 0.907 | 0.798 | 0.421 | 0.201 |
| JAX jit (factored) | 0.179 | 0.484 | 0.166 | 0.073 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.208 | 1.059 | 1.031 | 0.207 |
| Parakeet (separate projections) | 0.211 | 1.344 | 1.429 | 0.191 |
| JAX jit (factored) | 0.300 | 2.580 | 4.273 | 0.069 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.100 | Not run on this backend | 0.202 | — |
| Parakeet (NVRTC) | 0.092 | Not run on this backend | 0.086 | — |
| JAX jit | 0.152 | 0.798 | 0.083 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.502 | — | 0.339 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.305 | 4.008 | 0.787 | 0.860 |
| JAX jit (sorted segment reductions) | 0.434 | 6.064 | 0.424 | 0.483 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.378 | 2.344 | 0.339 | 0.326 |
| JAX jit (rolling hyperplane JVP) | 3.123 | 8.073 | 0.187 | 0.321 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.475 | 1.735 | 0.561 | 0.700 |
| JAX jit (rolling hyperplanes) | 3.116 | 5.468 | 0.220 | 0.347 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.791 | 1.714 | 0.461 | 0.612 |
| Parakeet (Arrow input) | 4.847 | 9.368 | 0.280 | 0.220 |
| pandas Categorical | — | 0.051 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.092 | 2.051 | 0.210 | 0.185 |
| JAX jit (static dictionary) | 0.208 | 0.350 | 0.078 | 0.119 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.149 | 0.759 | 0.400 | 0.679 |
| JAX jit (packed gather) | 0.177 | 1.060 | 0.098 | 0.121 |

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
| Parakeet | 0.361 | 3.241 | 2.108 | 0.265 |
| PyTorch matmul | 0.032 | 85.529 | 0.189 | 0.083 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.363 | 3.253 | 1.411 | 0.272 |
| PyTorch matmul | 0.052 | 8.007 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.458 | 3.497 | 1.961 | 0.249 |
| PyTorch matmul | 0.026 | 77.130 | 0.134 | 0.075 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.377 | 1.348 | 1.300 | 0.259 |
| PyTorch matmul | 0.054 | 9.161 | 0.001 | 0.010 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.059 | 3.012 | 0.005 | 0.453 |
| PyTorch eager | 0.432 | 11.286 | 0.001 | 0.004 |
| torch.compile | 0.404 | 0.471 | 1.300 | 2.174 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.948 | 167.268 | 6.368 | 11.301 |
| PyTorch eager | 5.201 | 51.711 | 0.006 | 0.202 |
| torch.compile | 2.158 | 35.917 | 4.027 | 5.229 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.394 | 1.506 | 2.450 | 0.910 |
| PyTorch eager | 0.054 | 0.384 | 0.095 | 0.024 |
| torch.compile | 0.097 | 0.284 | 3.198 | 5.995 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.415 | 2.284 | 2.858 | 0.843 |
| xarray with CuPy | 0.515 | — | 0.232 | — |
| xarray with NumPy | — | 3.459 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.113 | 2.122 | 0.588 | 1.822 |
| xarray with CuPy | 0.772 | — | 0.122 | — |
| xarray with NumPy | — | 9.932 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.220 | 2.654 | 0.412 | 0.415 |
| CuPy sparse | 0.540 | — | 8.640 | — |
| SciPy sparse | — | 7.167 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.348 | 1.807 | 0.452 | 0.387 |
| CuPy | 1.539 | — | 5.916 | — |
| Parakeet (Arrow batch to result) | 1.682 | 2.746 | 0.004 | 0.003 |
| NumPy | — | 0.499 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.353 | 19.116 | 3.433 | 1.064 |
| CuPy | 0.855 | — | 1.076 | — |
| NumPy | — | 4.697 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.869 | 0.795 | 1.658 | 1.154 |
| CuPy | 0.752 | — | 1.728 | — |
| NumPy | — | 11.488 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 0.969 | 0.553 | 0.747 |
| CuPy | 0.435 | — | 1.059 | — |
| NumPy | — | 0.761 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.161 | 0.900 | 1.230 | 0.525 |
| CuPy | 0.253 | — | 0.276 | — |
| NumPy | — | 0.518 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.359 | 1.706 | 0.734 | 0.854 |
| CuPy | 0.706 | — | 0.089 | — |
| NumPy | — | 1.573 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.169 | 0.517 | 0.872 | 0.289 |
| CuPy | 0.106 | — | 0.254 | — |
| NumPy | — | 0.369 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.256 | 0.223 | 0.209 | 0.195 |
| RDKit bulk (CPU) | 0.027 | 0.026 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.540 | 10.103 | 0.009 | 0.011 |
| RDKit parse and bulk (CPU) | 5.070 | 5.915 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.22/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.180 | 0.786 | 0.546 | 0.634 |
| JAX ragged_dot | 0.275 | 5.460 | 2.900 | 0.164 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.164 | 0.364 | 0.220 | 0.224 |
| CuPy | 0.352 | — | 0.608 | — |
| NumPy | — | 1.604 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.181 | 0.278 | 0.203 | 0.191 |
| CuPy | 0.211 | — | 0.179 | — |
| NumPy | — | 1.018 | — | 0.002 |

<!-- end measurements -->
