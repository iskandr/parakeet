# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.37 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.37) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.262 | 453.594 | 1.354 | 1.024 |
| Parakeet (comprehension) | 31.289 | 447.401 | 0.364 | 0.753 |
| Parakeet (par.* combinators) | 31.224 | 447.052 | 0.994 | 0.747 |
| Parakeet (par.map) | 31.267 | 449.775 | 0.366 | 0.753 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.405 | — | 0.206 | — |
| torch.compile | 18.741 | — | 8.785 | — |
| torch.compile (broadcast) | 74.917 | — | 6.856 | — |
| JAX jit | 130.170 | — | 0.493 | — |
| JAX jit (blocked GEMM) | 26.064 | 506.443 | 2.661 | 0.586 |
| Faiss (IndexFlatL2) | 17.697 | 249.940 | 0.084 | 0.406 |
| PyKeOps | 42.820 | 1,314.413 | 0.176 | 5.142 |
| Numba (parallel) | — | 1,909.793 | — | 3.072 |
| SciPy (cKDTree) | — | 3,849.457 | — | 4.243 |
| scikit-learn (brute) | — | 4,021.003 | — | 4.030 |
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
| Parakeet (NumPy style) · untiled | 7.527 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.627 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.599 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.695 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.224 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.674 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.358 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.730 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.298 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.875 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.495 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.931 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.508 | 845.420 | 2.571 | 1.699 |
| Parakeet (par.nn helpers) | 66.553 | 844.550 | 0.618 | 1.470 |
| Parakeet (comprehension) | 66.366 | 844.566 | 1.408 | 1.573 |
| Parakeet (par.* combinators) | 66.468 | 832.909 | 0.591 | 1.531 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 104.050 | — | 0.111 | — |
| torch.compile | 40.373 | — | 4.682 | — |
| torch.compile (broadcast) | 96.901 | — | 3.953 | — |
| JAX jit | 155.278 | — | 9.937 | — |
| JAX jit (blocked GEMM) | 55.669 | 2,626.169 | 2.348 | 2.650 |
| PyKeOps | 46.628 | 2,545.665 | 0.159 | 6.347 |
| Numba (parallel) | — | 2,851.166 | — | 3.965 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 17.189 | 406.064 | 4.720 | 1.032 |
| Parakeet (par.nn helpers) | 17.214 | 406.029 | 0.511 | 1.024 |
| Parakeet (par.* combinators) | 21.784 | 401.843 | 4.676 | 1.167 |
| CuPy | 129.141 | — | 5.752 | — |
| PyTorch SDPA | 12.661 | 25,337.781 | 0.021 | 27.981 |
| torch.compile | 12.741 | — | 0.135 | — |
| JAX jit | 26.498 | — | 4.401 | — |
| JAX jit (causal SDPA) | 26.479 | 2,773.474 | 0.685 | 3.493 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.958 | 5.238 | 0.554 | 0.257 |
| Parakeet (comprehension) | 13.425 | 5.285 | 0.367 | 0.246 |
| Parakeet (NumPy broadcast) | 13.436 | 6.376 | 0.328 | 0.251 |
| Parakeet (for loop) | 13.447 | 5.114 | 0.372 | 0.246 |
| CuPy | 26.420 | — | 1.061 | — |
| PyTorch (scatter_add) | 26.391 | 86.610 | 0.081 | 0.088 |
| torch.compile | 13.281 | — | 0.873 | — |
| JAX jit | 16.773 | — | 0.196 | — |
| JAX jit (segment sum) | 16.653 | 91.738 | 0.185 | 0.135 |
| Numba (parallel) | — | 5.479 | — | 1.307 |
| Numba (serial) | — | 54.254 | — | 0.528 |
| NumPy | — | 145.298 | — | 0.145 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 109.996 | Not run on this backend | 1.850 | — |
| Parakeet (BFS->DFS, CUDA) | 110.619 | Not run on this backend | 1.832 | — |
| XGBoost (CUDA hist, 1 tree) | 11.987 | — | 0.069 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.923 | — | 0.728 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.033 | — | 0.924 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.368 | — | 0.805 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.770 | — | 1.114 |
| scikit-learn (HistGB) | — | 163.830 | — | 0.194 |
| LightGBM (1 tree) | — | 2.630 | — | 0.587 |
| XGBoost (hist, 1 tree) | — | 1.979 | — | 0.350 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.001 | Not run on this backend | 0.067 | — |
| Parakeet (BFS->DFS, CUDA) | 65.045 | Not run on this backend | 0.067 | — |
| XGBoost (CUDA hist, 1 tree) | 7.581 | — | 0.017 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.350 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.252 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.609 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.236 | — | 0.004 |
| scikit-learn (HistGB) | — | 161.103 | — | 0.161 |
| LightGBM (1 tree) | — | 4.166 | — | 0.019 |
| XGBoost (hist, 1 tree) | — | 1.769 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.911 | 756.194 | 2.902 | 1.163 |
| Parakeet (par.nn helpers) | 38.816 | 749.851 | 0.278 | 1.154 |
| Parakeet (par.* combinators) | 38.982 | 751.437 | 0.734 | 1.413 |
| CuPy | 76.646 | — | 0.720 | — |
| PyTorch (cross_entropy) | 21.737 | 810.366 | 0.025 | 1.124 |
| torch.compile | 12.748 | — | 2.123 | — |
| JAX jit | 17.094 | — | 5.782 | — |
| JAX jit (blocked logsumexp) | 25.269 | 946.423 | 1.835 | 1.088 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.582 | 15.514 | 0.465 | 0.251 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.212 | 18.451 | 9.505 | 6.844 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.516 | 19.178 | 6.676 | 7.092 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.284 | Not run on this backend | 10.820 | — | 7.7e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.099 | Not run on this backend | 7.714 | — | 7.6e-05 | — | 110 |
| torch.compile FP32 | 4.308 | 9.637 | 16.109 | 18.535 | 6.2e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.479 | — | 5.504 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.539 | — | 9.888 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.351 | 12.277 | 58.268 | 0.588 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.757 | — | 19.318 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 19.085 | 77.442 | 0.034 | 0.099 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 10.648 | 103.112 | 9.580 | 10.450 | 1.6e-07 | 1.8e-07 | 175 |
| Parakeet par.nn.Module FP32 | 12.580 | 108.015 | 7.375 | 10.754 | 1.5e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.634 | Not run on this backend | 7.795 | — | 7.8e-05 | — | 180 |
| Parakeet par.nn.Module TF32 | 5.965 | Not run on this backend | 5.589 | — | 7.8e-05 | — | 188 |
| torch.compile FP32 | 8.628 | 53.700 | 12.365 | 8.404 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.917 | — | 8.841 | — | 7.5e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.087 | — | 9.248 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.739 | 120.388 | 80.596 | 1.199 | 1.8e-07 | 1.7e-07 | — |
| JAX jit TF32 | 5.837 | — | 25.745 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.831 | 447.681 | 0.070 | 0.571 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 48.682 | 437.122 | 8.748 | 13.922 | 1.8e-07 | 1.4e-07 | 231 |
| Parakeet par.nn.Module FP32 | 48.966 | 434.482 | 8.670 | 15.404 | 1.8e-07 | 1.4e-07 | 244 |
| Parakeet NumPy functional TF32 | 15.852 | Not run on this backend | 6.123 | — | 8.2e-05 (4 outlier leaves) | — | 240 |
| Parakeet par.nn.Module TF32 | 17.764 | Not run on this backend | 5.357 | — | 8.2e-05 (6 outlier leaves) | — | 254 |
| torch.compile FP32 | 45.482 | 285.703 | 15.341 | 11.302 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.977 | — | 14.422 | — | 8.1e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.558 | — | 11.568 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.429 | 546.443 | 80.646 | 1.434 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 19.997 | — | 27.927 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.37/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.734 | 0.473 |
| Parakeet TF32 PTX | 5.271 | 21.382 |
| Parakeet TF32 NVRTC | 5.618 | 13.930 |
| Parakeet TF32 nvcc | 5.690 | 19.497 |
| torch.compile FP32 | 8.640 | 14.601 |
| torch.compile TF32 | 7.138 | 9.572 |
| torch.compile SDPA TF32 | 7.263 | 8.992 |
| JAX jit FP32 | 10.124 | 80.841 |
| JAX jit TF32 | 5.674 | 26.048 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 16.984 | 1,554.076 | 0.661 | 2.370 |
| Parakeet (2D comprehension) | 17.016 | 1,492.917 | 0.436 | 1.702 |
| PyTorch (CUDA eager) | 377.164 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.603 | — | 198.321 | — |
| JAX (CUDA jit) | 45.962 | — | 8.515 | — |
| Numba (parallel) | — | 1,224.088 | — | 2.197 |
| PyTorch (shifted stencil) | — | 19,133.697 | — | 19.116 |
| JAX (jit shifted stencil) | — | 4,549.061 | — | 4.216 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.264 | 527.738 | 2.784 | 1.452 |
| Parakeet (online parfor, O(N) mem) | 846.949 | 770.462 | 1.438 | 1.617 |
| PyTorch (CUDA eager) | 54.548 | — | 0.309 | — |
| PyTorch (CUDA torch.compile) | 17.419 | — | 26.597 | — |
| JAX (CUDA jit) | 14.241 | — | 5.244 | — |
| SciPy (cdist + logsumexp) | — | 27,162.805 | — | 27.293 |
| Numba (parallel online) | — | 1,227.064 | — | 2.610 |
| PyTorch (cdist + logsumexp) | — | 2,366.468 | — | 2.436 |
| JAX (jit + logsumexp) | — | 516.819 | — | 0.565 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.722 | 128.290 | 0.310 | 0.316 |
| Parakeet (NumPy vectorized) | 9.867 | 131.657 | 1.002 | 0.437 |
| PyTorch (CUDA eager) | 1,027.780 | — | 1.028 | — |
| JAX (CUDA jit) | 41.227 | — | 0.202 | — |
| NumPy (vectorized RK4) | — | 83,645.475 | — | 84.614 |
| Numba (parallel) | — | 741.580 | — | 1.218 |
| PyTorch (vectorized RK4) | — | 5,515.194 | — | 5.524 |
| JAX (jit + fori_loop) | — | 9,737.649 | — | 9.530 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 803.995 | 289.081 | 1.663 | 0.666 |
| Parakeet (par.value_and_grad) | 81.312 | 292.275 | 0.790 | 0.770 |
| Parakeet (closed-form grad) | 81.921 | 289.349 | 0.625 | 0.703 |
| PyTorch (CUDA autograd) | 42.050 | — | 0.108 | — |
| JAX (CUDA jit + value_and_grad) | 37.589 | — | 0.491 | — |
| NumPy (vectorized GD) | — | 945.928 | — | 0.985 |
| Numba (parallel) | — | 294.751 | — | 1.467 |
| PyTorch (autograd GD) | — | 601.655 | — | 0.587 |
| JAX (jit + value_and_grad) | — | 2,468.407 | — | 2.657 |
| scikit-learn (L-BFGS solver) | — | 360.536 | — | 0.347 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.362 | 8.756 | 0.355 | 0.475 |
| JAX (sorted segment sum) | 6.618 | — | 0.209 | — |
| Parakeet (comprehension) | Not run on this backend | 9.155 | — | 0.226 |
| Parakeet (loop, 1T) | Not run on this backend | 8.305 | — | 0.236 |
| SciPy (scipy.sparse CSR) | — | 64.053 | — | 0.065 |
| Numba (parallel) | — | 149.970 | — | 1.859 |
| PyTorch (sparse CSR mm) | — | 9.776 | — | 0.235 |
| JAX (jit segment_sum) | — | 156.183 | — | 0.263 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.686 | 2.208 | 0.585 | 0.187 |
| JAX (batched anti-diagonals) | 4.722 | — | 0.161 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.682 | — | 0.238 |
| Numba (parallel) | — | 6.111 | — | 0.738 |
| NumPy (anti-diagonal batched) | — | 594.285 | — | 0.621 |
| PyTorch (anti-diagonal batched) | — | 161.894 | — | 0.190 |
| JAX (vmap + lax.scan) | — | 94.623 | — | 0.351 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.200 | 0.978 | 0.749 | 0.256 |
| JAX (jit + lax.scan) | 3.705 | 46.435 | 0.170 | 0.194 |
| NumPy (batched vectorized) | — | 499.384 | — | 0.529 |
| Numba (parallel) | — | 3.192 | — | 1.091 |
| PyTorch (batched vectorized) | — | 55.211 | — | 0.053 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.188 | 6.349 | 0.464 | 2.033 |
| Parakeet (par.map) | 0.184 | Not run on this backend | 0.267 | — |
| Parakeet (comprehension) | 0.178 | 3.560 | 0.262 | 0.131 |
| PyTorch (torch.compile) | 0.188 | — | 4.037 | — |
| PyTorch (eager) | 0.762 | — | 0.054 | — |
| JAX (jit) | 0.251 | — | 0.198 | — |
| Parakeet (par operators) | Not run on this backend | 3.493 | — | 0.131 |
| Parakeet (loop, 1T) | Not run on this backend | 3.451 | — | 0.130 |
| NumPy (broadcast) | — | 118.260 | — | 0.146 |
| Numba (parallel) | — | 7.142 | — | 1.621 |
| Numba (1T) | — | 85.407 | — | 0.294 |
| PyTorch (CPU) | — | 338.584 | — | 0.336 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.181 | Not run on this backend | 0.237 | — |
| Parakeet (comprehension) | 0.185 | 3.627 | 0.273 | 0.125 |
| JAX (jit) | 4.415 | — | 0.090 | — |
| Parakeet (par operators) | Not run on this backend | 3.631 | — | 0.125 |
| Parakeet (loop, 1T) | Not run on this backend | 106.024 | — | 0.204 |
| NumPy (vectorized) | — | 1,306.972 | — | 1.325 |
| Numba (parallel) | — | 7.579 | — | 0.469 |
| Numba (1T) | — | 101.296 | — | 0.269 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.267 | Not run on this backend | 0.496 | — |
| Parakeet (NumPy) | 0.264 | 0.809 | 0.438 | 0.181 |
| Parakeet (comprehension) | 0.270 | 0.840 | 0.559 | 0.165 |
| PyTorch (torch.compile) | 0.573 | — | 1.168 | — |
| JAX (jit) | 0.452 | — | 2.068 | — |
| Parakeet (par operators) | Not run on this backend | 0.426 | — | 0.327 |
| Parakeet (loop, 1T) | Not run on this backend | 19.114 | — | 0.233 |
| NumPy (broadcast) | — | 854.094 | — | 0.855 |
| Numba (parallel) | — | 2.097 | — | 0.414 |
| PyTorch (broadcast) | — | 145.016 | — | 0.138 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.407 | 2.542 | 0.399 | 0.225 |
| Parakeet (par.parfor) | 0.379 | Not run on this backend | 0.348 | — |
| Parakeet (comprehension) | 0.385 | 2.543 | 0.361 | 0.336 |
| PyTorch (torch.compile) | 0.342 | — | 3.705 | — |
| JAX (jit) | 2.193 | — | 0.081 | — |
| Parakeet (par operators) | Not run on this backend | 2.587 | — | 0.220 |
| Parakeet (loop, 1T) | Not run on this backend | 6.107 | — | 0.428 |
| NumPy (slicing) | — | 39.179 | — | 0.039 |
| Numba (parallel) | — | 1.333 | — | 0.558 |
| PyTorch (conv2d) | — | 161.712 | — | 0.159 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.660 | Not run on this backend | 0.356 | — |
| JAX (associative_scan) | 1.145 | — | 1.057 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.512 | — | 0.431 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.696 | — | 0.421 |
| Parakeet (1T) | Not run on this backend | 27.816 | — | 0.274 |
| SciPy (lfilter) | — | 110.803 | — | 0.111 |
| Numba (1T) | — | 36.932 | — | 0.146 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.624 | 10.969 | 1.118 | 0.452 |
| Parakeet (comprehension) | 1.620 | 10.959 | 0.901 | 0.459 |
| PyTorch (torch.compile) | 0.767 | — | 2.036 | — |
| JAX (jit) | 0.919 | — | 0.439 | — |
| Parakeet (loop, 1T) | Not run on this backend | 78.297 | — | 0.325 |
| NumPy (matmul + add.at) | — | 135.027 | — | 0.139 |
| Numba (parallel) | — | 10.865 | — | 2.248 |
| PyTorch (cdist + scatter) | — | 141.536 | — | 0.117 |
| scikit-learn (KMeans, 1 iter) | — | 28.551 | — | 0.052 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.37/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.773 | Not run on this backend | 0.539 | — |
| Parakeet (Biotite sequences to score) | 11.827 | 2.335 | 0.737 | 0.380 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.479 | — | 0.271 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.925 | — | 0.707 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.214 | — | 0.573 |
| Biopython (C PairwiseAligner) | — | 13.245 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.308 | — | 0.022 |
| parasail (C SIMD) | — | 9.669 | — | 0.010 |
| Numba (parallel) | — | 0.341 | — | 1.131 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.572 | Not run on this backend | 0.681 | — |
| Parakeet (list[str] to result) | 2.558 | 0.970 | 0.652 | 0.227 |
| Parakeet (pandas Arrow strings to result) | 2.213 | 0.673 | 0.388 | 0.218 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.312 | — | 0.441 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.640 | — | 0.174 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.764 | — | 0.164 |
| edlib (C++ Myers) | — | 6.276 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.772 | — | 0.005 |
| Numba (parallel) | — | 5.998 | — | 1.753 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.205 | Not run on this backend | 1.107 | — |
| PyTorch (torch.compile float32) | 0.869 | — | 3.145 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.507 | — | 0.910 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.787 | — | 0.314 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.384 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 285.193 | — | 0.286 |
| Numba (parallel) | — | 5.989 | — | 0.691 |
| SciPy (cdist jaccard) | — | 7,777.392 | — | 7.787 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.587 | Not run on this backend | 5.378 | — |
| Parakeet (comprehension) | 0.653 | Not run on this backend | 5.312 | — |
| Parakeet (Biotite atoms to result) | 2.325 | Not run on this backend | 5.220 | — |
| PyTorch (batched SVD) | 2.115 | 6.437 | 0.912 | 0.043 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.415 | — | 2.666 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.431 | — | 2.392 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.179 | — | 1.665 |
| NumPy (batched SVD) | — | 25.017 | — | 0.028 |
| Biotite (batched f32) | — | 22.871 | — | 0.025 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.167 | — | 2.483 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.438 | Not run on this backend | 0.306 | — |
| PyTorch (scatter_add) | 0.971 | — | 0.036 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 3.586 | — | 0.212 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.747 | — | 0.175 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.738 | — | 0.159 |
| NumPy (6× bincount) | — | 46.184 | — | 0.052 |
| Numba (1T) | — | 18.566 | — | 0.415 |
| Numba (parallel) | — | 12.245 | — | 1.764 |
| PyTorch (scatter) | — | 18.911 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.133 | 1.027 | 0.523 | 0.267 |
| Parakeet (par.parfor) | 0.130 | 0.767 | 0.710 | 0.211 |
| Parakeet (NumPy) | 0.312 | 1.574 | 1.670 | 0.846 |
| Parakeet (Biotite atoms to result) | 2.868 | Not run on this backend | 2.299 | — |
| PyTorch (torch.compile) | 0.162 | — | 2.050 | — |
| JAX (jit) | 0.259 | — | 0.441 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.148 | — | 0.205 |
| NumPy (broadcast) | — | 35.255 | — | 0.044 |
| Biotite (dihedral) | — | 36.730 | — | 0.038 |
| Numba (parallel) | — | 0.358 | — | 0.801 |
| PyTorch (vectorized) | — | 5.763 | — | 0.007 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.083 | — | 1.390 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.965 | Not run on this backend | 0.578 | — |
| Parakeet (filter_pairs) | 1.925 | Not run on this backend | 0.612 | — |
| Parakeet (Biotite atoms to result) | 4.287 | 2.140 | 0.519 | 0.265 |
| PyTorch (cdist + nonzero) | 1.068 | — | 0.045 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.722 | — | 0.759 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.018 | — | 0.223 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.912 | — | 0.207 |
| Parakeet (loop, 1T) | Not run on this backend | 18.297 | — | 0.204 |
| SciPy (cKDTree.query_pairs) | — | 5.336 | — | 0.005 |
| Biotite (CellList) | — | 6.565 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.171 | — | 0.949 |
| SciPy (cdist full matrix) | — | 104.657 | — | 0.107 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 169.728 | 68.598 | 0.968 | 0.447 |
| Parakeet (FASTQ text pairs to result) | 232.347 | 96.133 | 0.929 | 0.439 |
| Parakeet (read comprehension) | Not run on this backend | 73.489 | — | 0.536 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 427.006 | — | 0.811 |
| Numba (parallel rolling) | — | 587.139 | — | 3.394 |
| Biotite (KmerAlphabet) | — | 4,131.507 | — | 4.252 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.484 | Not run on this backend | 1.059 | — |
| Parakeet (list[str] to result) | 8.960 | 1.747 | 0.319 | 0.135 |
| Parakeet (packed, multicore) | Not run on this backend | 0.517 | — | 0.475 |
| Parakeet (packed, 1T) | Not run on this backend | 10.264 | — | 0.396 |
| Numba (same unitig scoring, parallel) | — | 0.243 | — | 0.000 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.632 | Not run on this backend | 1.157 | — |
| Parakeet (list[str] to abundance) | 57.248 | 35.856 | 1.168 | 0.723 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 5.956 | — | 0.666 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 98.955 | — | 0.624 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 80.523 | — | 0.597 |
| Numba (parallel EC + EM) | — | 9.604 | — | 3.709 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 19.805 | 1.594 | 2.832 | 1.121 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 2.119 | — | 1.425 |
| Parakeet (1T) | Not run on this backend | 21.766 | — | 0.024 |
| Numba (parallel, 32T) | — | 41.987 | — | 9.905 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,866.158 | — | 1.878 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.732 | 1.121 | 1.413 | 0.587 |
| Parakeet (pandas, dense keys) | 2.720 | 1.246 | 0.737 | 0.505 |
| Parakeet (SeriesGroupBy .agg) | 2.716 | 1.269 | 0.555 | 0.392 |
| Parakeet (pandas, dynamic keys) | 4.445 | 2.085 | 1.388 | 0.676 |
| Parakeet (direct pd.DataFrame) | 4.975 | 2.615 | 0.874 | 0.569 |
| pandas (eager) | — | 15.955 | — | 0.023 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.866 | 2.575 | 1.662 | 0.953 |
| Parakeet (direct pd.DataFrame) | 6.558 | 3.239 | 1.214 | 0.959 |
| pandas (eager) | — | 29.884 | — | 0.031 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.353 | 1.593 | 1.180 | 0.613 |
| Parakeet (direct pd.DataFrame) | 9.517 | 3.128 | 1.101 | 0.604 |
| pandas (eager) | — | 9.057 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.527 | 1.525 | 0.508 | 0.170 |
| Parakeet (direct pd.DataFrame) | 3.423 | 2.046 | 0.405 | 0.169 |
| pandas (eager) | — | 5.120 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.514 | 1.990 | 1.148 | 0.460 |
| Parakeet (direct pd.Series) | 4.684 | 2.118 | 0.706 | 0.457 |
| pandas (eager) | — | 24.512 | — | 0.032 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.022 | 4.744 | 1.074 | 0.274 |
| Parakeet (direct pd.Series) | 8.273 | 4.883 | 0.707 | 0.277 |
| pandas (eager) | — | 36.796 | — | 0.039 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.635 | 0.902 | 0.539 | 0.204 |
| Parakeet (direct pd.Series Arrow) | 2.906 | 1.082 | 0.392 | 0.204 |
| pandas (eager, object str) | — | 18.577 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 19.207 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.060 | 6.150 | 0.569 | 0.310 |
| Parakeet (direct pd.Series Float64) | 10.549 | 7.108 | 0.390 | 0.313 |
| pandas (eager) | — | 24.323 | — | 0.026 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.287 | 1.403 | 0.334 | 0.217 |
| Parakeet (direct pd.DataFrame) | 3.110 | 1.842 | 0.228 | 0.213 |
| pandas (eager) | — | 20.435 | — | 0.026 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.718 | 0.199 | 0.226 | 0.136 |
| Python class + NumPy (eager) | — | 3.003 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.076 | 2.031 | 0.197 | 0.112 |
| Parakeet (Alphabet LUT) | 3.144 | 0.652 | 0.189 | 0.112 |
| Parakeet (loop) | 2.577 | Not run on this backend | 0.198 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.456 | — | 0.151 |
| NumPy (broadcast) | — | 8.163 | — | 0.009 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.875 | 0.328 | 1.581 | 0.946 |
| pandas (eager) | — | 0.381 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.885 | 0.609 | 0.265 | 0.165 |
| pandas (eager) | — | 1.350 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.076 | 1.025 | 0.316 | 0.299 |
| pandas (eager) | — | 6.483 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.429 | 0.828 | 0.520 | 0.393 |
| pandas (eager) | — | 3.214 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.213 | 0.516 |
| Parakeet (comprehension) | 0.187 | 0.305 |
| Parakeet (par.* combinators) | 0.180 | 0.305 |
| Parakeet (par.map) | 0.239 | 0.304 |
| Parakeet (for loop) | 0.214 | 0.311 |
| Numba (parallel) | 0.040 | 0.885 |
| Faiss (IndexFlatL2) | 0.048 | 0.001 |
| SciPy (cKDTree) | 2.277 | 0.003 |
| scikit-learn (brute) | 3.059 | 0.010 |
| PyKeOps | 0.064 | 3.832 |
| PyTorch (cdist) | 59.664 | 0.051 |
| NumPy | 7.072 | 0.009 |
| JAX jit (blocked GEMM) | 1.310 | 0.101 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.027 | 0.822 |
| Parakeet (par.nn helpers) | 0.978 | 0.629 |
| Parakeet (comprehension) | 0.963 | 0.733 |
| Parakeet (par.* combinators) | 0.946 | 0.697 |
| Parakeet (for loop) | 0.513 | 0.205 |
| Numba (parallel) | 5.995 | 1.144 |
| PyKeOps | 5.996 | 3.840 |
| SciPy (cdist) | 1.293 | 0.004 |
| PyTorch (cdist) | 63.157 | 0.088 |
| NumPy | 7.758 | 0.008 |
| JAX jit (blocked GEMM) | 0.509 | 0.052 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.953 | 0.032 |
| Parakeet (comprehension) | 0.987 | 0.002 |
| Parakeet (par.* combinators) | 0.975 | 0.002 |
| Parakeet (par.map) | 0.992 | 0.002 |
| Parakeet (for loop) | 0.966 | 0.001 |
| Numba (parallel) | 3.472 | 0.007 |
| Faiss (IndexFlatL2) | 0.736 | 0.004 |
| SciPy (cKDTree) | 10.228 | 0.010 |
| scikit-learn (brute) | 103.247 | 0.105 |
| PyKeOps | 5.998 | 0.007 |
| PyTorch (cdist) | 77.506 | 0.091 |
| NumPy | 309.457 | 0.305 |
| JAX jit (blocked GEMM) | 3.144 | 0.063 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.154 | 0.004 |
| Parakeet (par.nn helpers) | 3.167 | 0.004 |
| Parakeet (comprehension) | 3.155 | 0.004 |
| Parakeet (par.* combinators) | 3.186 | 0.004 |
| Parakeet (for loop) | 3.545 | 0.005 |
| Numba (parallel) | 5.042 | 0.011 |
| PyKeOps | 4.662 | 0.006 |
| SciPy (cdist) | 76.481 | 0.075 |
| PyTorch (cdist) | 101.786 | 0.153 |
| NumPy | 325.200 | 0.333 |
| JAX jit (blocked GEMM) | 3.969 | 0.096 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.142 | 0.599 |
| Parakeet (par.nn helpers) | 0.936 | 0.597 |
| Parakeet (par.* combinators) | 1.000 | 0.740 |
| PyTorch SDPA | 145.319 | 0.597 |
| NumPy | 4.074 | 0.031 |
| JAX jit (causal SDPA) | 1.095 | 0.100 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.592 | 0.404 |
| Parakeet (par.nn helpers) | 1.549 | 0.402 |
| Parakeet (par.* combinators) | 1.579 | 0.517 |
| PyTorch (cross_entropy) | 11.998 | 0.009 |
| NumPy | 2.189 | 0.005 |
| JAX jit (blocked logsumexp) | 1.859 | 0.118 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.375 | 0.252 |
| Parakeet (comprehension) | 0.366 | 0.236 |
| Parakeet (NumPy broadcast) | 0.381 | 0.245 |
| Parakeet (for loop) | 0.372 | 0.240 |
| Numba (parallel) | 17.999 | 1.508 |
| Numba (serial) | 0.296 | 0.308 |
| PyTorch (scatter_add) | 0.515 | 0.001 |
| NumPy | 0.728 | 0.001 |
| JAX jit (segment sum) | 0.429 | 0.060 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.37 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`4795f986f7cb`](https://github.com/iskandr/parakeet/commit/4795f986f7cb06b9a726c6cb31f13a798489a767).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.13.0+cu129, 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.13.0+cpu | 0.12.1 |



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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.37/benchmarks)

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
| Parakeet (planned) | 0.178 | 0.451 | 0.910 | 0.372 |
| Parakeet (source order) | 0.151 | 0.449 | 0.389 | 0.158 |
| JAX jit (factored) | 0.141 | 0.369 | 0.203 | 0.131 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.322 | 0.650 | 0.129 |
| Parakeet (source order) | 0.899 | 0.171 | 0.502 | 0.113 |
| JAX jit (factored) | 0.102 | 0.078 | 0.192 | 0.035 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.128 | 0.258 | 0.661 | 0.144 |
| Parakeet (source order) | 0.983 | 0.305 | 0.543 | 0.133 |
| JAX jit (factored) | 0.125 | 0.245 | 0.127 | 0.050 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.232 | 0.762 | 1.253 | 0.168 |
| Parakeet (separate projections) | 0.232 | 0.561 | 1.859 | 0.163 |
| JAX jit (factored) | 0.319 | 1.645 | 6.035 | 0.060 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.126 | Not run on this backend | 0.392 | — |
| Parakeet (NVRTC) | 0.122 | Not run on this backend | 0.112 | — |
| JAX jit | 0.188 | 0.163 | 0.109 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.206 | — | 0.250 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.454 | 1.669 | 0.931 | 0.545 |
| JAX jit (sorted segment reductions) | 0.476 | 4.844 | 0.333 | 0.195 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.265 | 1.450 | 0.388 | 0.281 |
| JAX jit (rolling hyperplane JVP) | 2.582 | 4.769 | 0.162 | 0.190 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.427 | 1.170 | 0.617 | 0.516 |
| JAX jit (rolling hyperplanes) | 3.250 | 1.664 | 0.176 | 0.137 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.016 | 0.477 | 0.553 | 0.432 |
| Parakeet (Arrow input) | 1.732 | 0.862 | 0.434 | 0.266 |
| pandas Categorical | — | 0.071 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.122 | 0.275 | 0.210 | 0.110 |
| JAX jit (static dictionary) | 0.109 | 0.198 | 0.196 | 0.149 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.211 | 0.527 | 0.430 | 0.304 |
| JAX jit (packed gather) | 0.134 | 0.185 | 0.099 | 0.051 |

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
| Parakeet | 0.496 | 0.864 | 2.480 | 0.329 |
| PyTorch matmul | 0.044 | 42.843 | 0.000 | 0.043 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.487 | 0.620 | 1.754 | 0.599 |
| PyTorch matmul | 0.072 | 9.937 | 0.000 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.499 | 1.012 | 2.405 | 0.245 |
| PyTorch matmul | 0.037 | 0.189 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.503 | 0.455 | 1.600 | 0.451 |
| PyTorch matmul | 0.075 | 0.119 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.772 | 1.403 | 0.006 | 0.370 |
| PyTorch eager | 0.498 | 1.423 | 0.001 | 0.001 |
| torch.compile | 0.593 | 0.469 | 1.458 | 1.867 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.362 | 23.268 | 8.787 | 5.262 |
| PyTorch eager | 6.627 | 13.887 | 0.007 | 0.017 |
| torch.compile | 2.936 | 7.012 | 10.935 | 5.548 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.521 | 0.816 | 3.355 | 1.126 |
| PyTorch eager | 0.081 | 23.982 | 0.099 | 0.033 |
| torch.compile | 0.198 | 23.984 | 6.163 | 14.733 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.579 | 1.204 | 3.384 | 0.625 |
| xarray with CuPy | 0.699 | — | 0.371 | — |
| xarray with NumPy | — | 5.930 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.793 | 1.238 | 0.680 | 0.467 |
| xarray with CuPy | 0.996 | — | 0.157 | — |
| xarray with NumPy | — | 8.363 | — | 0.019 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.284 | 1.217 | 0.491 | 0.279 |
| CuPy sparse | 0.733 | — | 10.119 | — |
| SciPy sparse | — | 6.467 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.301 | 0.617 | 0.549 | 0.329 |
| CuPy | 2.178 | — | 7.001 | — |
| Parakeet (Arrow batch to result) | 2.161 | 1.356 | 0.003 | 0.002 |
| NumPy | — | 0.648 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.292 | 7.282 | 3.958 | 0.769 |
| CuPy | 1.161 | — | 1.188 | — |
| NumPy | — | 3.705 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.644 | 0.482 | 2.240 | 0.874 |
| CuPy | 1.118 | — | 1.924 | — |
| NumPy | — | 2.235 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.383 | 0.423 | 0.762 | 0.611 |
| CuPy | 0.644 | — | 1.207 | — |
| NumPy | — | 0.669 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.255 | 0.515 | 1.271 | 0.495 |
| CuPy | 0.399 | — | 0.343 | — |
| NumPy | — | 0.454 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.394 | 0.887 | 0.993 | 0.846 |
| CuPy | 1.120 | — | 0.109 | — |
| NumPy | — | 1.348 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.243 | 0.146 | 1.084 | 0.287 |
| CuPy | 0.153 | — | 0.286 | — |
| NumPy | — | 0.444 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.347 | 0.030 | 0.235 | 0.122 |
| RDKit bulk (CPU) | 0.035 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.451 | 7.764 | 0.013 | 0.009 |
| RDKit parse and bulk (CPU) | 7.538 | 4.887 | 0.008 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.37/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.246 | 0.442 | 0.606 | 0.405 |
| JAX ragged_dot | 0.233 | 3.233 | 3.938 | 0.076 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.291 | 0.252 | 0.157 |
| CuPy | 0.547 | — | 0.681 | — |
| NumPy | — | 1.491 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 0.221 | 0.227 | 0.125 |
| CuPy | 0.328 | — | 0.208 | — |
| NumPy | — | 0.696 | — | 0.001 |

<!-- end measurements -->
