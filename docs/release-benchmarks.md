# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.34 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.34) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.425 | 438.823 | 1.056 | 1.364 |
| Parakeet (comprehension) | 30.388 | 473.918 | 0.300 | 0.866 |
| Parakeet (par.* combinators) | 30.919 | 363.063 | 0.776 | 0.873 |
| Parakeet (par.map) | 30.466 | 428.620 | 0.290 | 0.824 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.326 | — | 0.205 | — |
| torch.compile | 19.843 | — | 5.296 | — |
| torch.compile (broadcast) | 80.193 | — | 6.844 | — |
| JAX jit | 130.524 | — | 0.314 | — |
| JAX jit (blocked GEMM) | 24.726 | 848.761 | 2.138 | 1.008 |
| Faiss (IndexFlatL2) | 18.131 | 1,112.660 | 0.086 | 1.207 |
| PyKeOps | 42.848 | 1,284.567 | 0.148 | 7.923 |
| Numba (parallel) | — | 1,606.070 | — | 2.870 |
| SciPy (cKDTree) | — | 2,689.047 | — | 3.040 |
| scikit-learn (brute) | — | 10,721.663 | — | 10.488 |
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
| Parakeet (NumPy style) · untiled | 7.375 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.433 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.398 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.492 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.191 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.504 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.278 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.522 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.657 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.718 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.574 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.749 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.419 | 2,571.040 | 1.912 | 2.965 |
| Parakeet (par.nn helpers) | 68.481 | 2,545.560 | 0.351 | 2.982 |
| Parakeet (comprehension) | 68.324 | 2,476.864 | 0.999 | 2.903 |
| Parakeet (par.* combinators) | 68.490 | 2,467.864 | 0.346 | 2.856 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.475 | — | 0.090 | — |
| torch.compile | 37.413 | — | 3.721 | — |
| torch.compile (broadcast) | 98.981 | — | 3.156 | — |
| JAX jit | 150.581 | — | 7.177 | — |
| JAX jit (blocked GEMM) | 49.084 | 5,410.883 | 1.340 | 5.975 |
| PyKeOps | 46.695 | 2,442.318 | 0.135 | 8.667 |
| Numba (parallel) | — | 2,387.957 | — | 4.208 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.947 | 572.820 | 2.794 | 1.375 |
| Parakeet (par.nn helpers) | 20.949 | 552.875 | 0.261 | 1.374 |
| Parakeet (par.* combinators) | 14.786 | 575.387 | 2.779 | 1.490 |
| CuPy | 126.852 | — | 4.844 | — |
| PyTorch SDPA | 14.161 | 112,155.162 | 0.060 | 121.185 |
| torch.compile | 14.292 | — | 0.108 | — |
| JAX jit | 24.078 | — | 3.046 | — |
| JAX jit (causal SDPA) | 24.055 | 2,143.088 | 0.508 | 2.229 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.316 | 22.099 | 0.413 | 0.348 |
| Parakeet (comprehension) | 13.311 | 28.271 | 0.351 | 0.335 |
| Parakeet (NumPy broadcast) | 13.337 | 27.494 | 0.273 | 0.326 |
| Parakeet (for loop) | 13.358 | 27.366 | 0.306 | 0.325 |
| CuPy | 26.343 | — | 0.871 | — |
| PyTorch (scatter_add) | 26.337 | 76.169 | 0.062 | 0.093 |
| torch.compile | 13.212 | — | 0.908 | — |
| JAX jit | 13.002 | — | 0.155 | — |
| JAX jit (segment sum) | 25.164 | 60.211 | 0.141 | 0.165 |
| Numba (parallel) | — | 15.657 | — | 2.912 |
| Numba (serial) | — | 52.347 | — | 0.402 |
| NumPy | — | 136.362 | — | 0.133 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 108.776 | Not run on this backend | 1.315 | — |
| Parakeet (BFS->DFS, CUDA) | 114.781 | Not run on this backend | 1.207 | — |
| XGBoost (CUDA hist, 1 tree) | 4.837 | — | 0.059 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.789 | — | 1.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 14.200 | — | 1.191 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 26.987 | — | 1.048 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.869 | — | 1.293 |
| scikit-learn (HistGB) | — | 72.899 | — | 0.106 |
| LightGBM (1 tree) | — | 4.794 | — | 0.043 |
| XGBoost (hist, 1 tree) | — | 3.413 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 68.139 | Not run on this backend | 0.071 | — |
| Parakeet (BFS->DFS, CUDA) | 73.221 | Not run on this backend | 0.076 | — |
| XGBoost (CUDA hist, 1 tree) | 4.508 | — | 0.005 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.068 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.508 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.157 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.483 | — | 0.007 |
| scikit-learn (HistGB) | — | 60.939 | — | 0.069 |
| LightGBM (1 tree) | — | 7.740 | — | 0.029 |
| XGBoost (hist, 1 tree) | — | 3.244 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.087 | 2,379.894 | 1.800 | 2.929 |
| Parakeet (par.nn helpers) | 38.075 | 2,471.420 | 0.239 | 2.714 |
| Parakeet (par.* combinators) | 37.876 | 2,496.480 | 0.567 | 2.812 |
| CuPy | 79.024 | — | 0.607 | — |
| PyTorch (cross_entropy) | 20.609 | 920.711 | 0.020 | 1.052 |
| torch.compile | 14.029 | — | 1.775 | — |
| JAX jit | 16.234 | — | 4.386 | — |
| JAX jit (blocked logsumexp) | 22.646 | 1,984.772 | 0.697 | 2.239 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.556 | 36.351 | 0.416 | 0.171 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.080 | 34.970 | 8.510 | 10.168 | 4.9e-08 | 1e-07 | 131 |
| Parakeet par.nn.Module FP32 | 2.058 | 33.862 | 4.724 | 7.733 | 4.4e-08 | 1.1e-07 | 110 |
| Parakeet NumPy functional TF32 | 2.065 | Not run on this backend | 8.583 | — | 8e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.081 | Not run on this backend | 6.611 | — | 8e-05 | — | 112 |
| torch.compile FP32 | 2.763 | 61.819 | 11.236 | 26.275 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 2.793 | — | 4.373 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 2.863 | — | 7.577 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.161 | 34.307 | 16.808 | 1.387 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.622 | — | 5.185 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.827 | 185.314 | 0.026 | 0.524 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.689 | 392.467 | 7.838 | 13.829 | 1.5e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 11.396 | 343.317 | 5.788 | 11.902 | 1.5e-07 | 2.1e-07 | 191 |
| Parakeet NumPy functional TF32 | 5.418 | Not run on this backend | 7.753 | — | 7.8e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 5.298 | Not run on this backend | 6.264 | — | 7.8e-05 | — | 203 |
| torch.compile FP32 | 8.301 | 233.080 | 9.284 | 14.853 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.742 | — | 7.199 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 4.684 | — | 7.668 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.442 | 275.797 | 28.136 | 1.405 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.194 | — | 7.009 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.022 | 1,153.676 | 0.055 | 1.659 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 53.196 | 1,813.280 | 7.566 | 20.534 | 1.8e-07 | 1.2e-07 | 285 |
| Parakeet par.nn.Module FP32 | 54.548 | 1,400.410 | 7.566 | 18.637 | 1.9e-07 | 1.3e-07 | 260 |
| Parakeet NumPy functional TF32 | 19.377 | Not run on this backend | 8.507 | — | 8.2e-05 (5 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 20.379 | Not run on this backend | 7.709 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.838 | 911.760 | 12.158 | 16.982 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.970 | — | 10.157 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.025 | — | 9.003 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.668 | 1,115.666 | 28.276 | 2.595 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.977 | — | 7.852 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.34/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.959 | 0.443 |
| Parakeet TF32 PTX | 5.090 | 14.188 |
| Parakeet TF32 NVRTC | 5.117 | 9.164 |
| Parakeet TF32 nvcc | 5.041 | 12.128 |
| torch.compile FP32 | 8.346 | 1.530 |
| torch.compile TF32 | 4.564 | 0.544 |
| torch.compile SDPA TF32 | 4.764 | 0.504 |
| JAX jit FP32 | 9.437 | 26.307 |
| JAX jit TF32 | 4.835 | 7.119 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.136 | 2,166.777 | 0.497 | 3.854 |
| Parakeet (2D comprehension) | 24.238 | 2,115.647 | 0.289 | 2.347 |
| PyTorch (CUDA eager) | 305.456 | — | 0.349 | — |
| PyTorch (CUDA torch.compile) | 16.569 | — | 99.251 | — |
| JAX (CUDA jit) | 19.350 | — | 4.260 | — |
| Numba (parallel) | — | 1,154.330 | — | 1.992 |
| PyTorch (shifted stencil) | — | 16,859.395 | — | 15.275 |
| JAX (jit shifted stencil) | — | 2,461.164 | — | 3.296 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.402 | 1,258.893 | 2.078 | 2.175 |
| Parakeet (online parfor, O(N) mem) | 849.408 | 1,783.109 | 1.302 | 2.502 |
| PyTorch (CUDA eager) | 47.207 | — | 0.231 | — |
| PyTorch (CUDA torch.compile) | 16.625 | — | 20.766 | — |
| JAX (CUDA jit) | 11.493 | — | 3.796 | — |
| SciPy (cdist + logsumexp) | — | 22,547.595 | — | 21.986 |
| Numba (parallel online) | — | 1,124.012 | — | 4.031 |
| PyTorch (cdist + logsumexp) | — | 2,895.756 | — | 2.881 |
| JAX (jit + logsumexp) | — | 1,327.179 | — | 1.588 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.634 | 641.165 | 0.247 | 0.850 |
| Parakeet (NumPy vectorized) | 10.008 | 740.777 | 0.510 | 1.103 |
| PyTorch (CUDA eager) | 858.739 | — | 0.859 | — |
| JAX (CUDA jit) | 34.516 | — | 0.174 | — |
| NumPy (vectorized RK4) | — | 33,137.170 | — | 35.803 |
| Numba (parallel) | — | 628.608 | — | 1.376 |
| PyTorch (vectorized RK4) | — | 11,575.719 | — | 9.688 |
| JAX (jit + fori_loop) | — | 5,710.618 | — | 5.497 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.861 | 993.492 | 1.395 | 1.427 |
| Parakeet (par.value_and_grad) | 67.628 | 2,689.422 | 0.737 | 3.037 |
| Parakeet (closed-form grad) | 67.601 | 2,692.360 | 0.625 | 2.865 |
| PyTorch (CUDA autograd) | 35.436 | — | 0.116 | — |
| JAX (CUDA jit + value_and_grad) | 30.458 | — | 0.346 | — |
| NumPy (vectorized GD) | — | 2,571.455 | — | 2.341 |
| Numba (parallel) | — | 145.439 | — | 1.608 |
| PyTorch (autograd GD) | — | 6,940.259 | — | 6.349 |
| JAX (jit + value_and_grad) | — | 5,181.854 | — | 5.553 |
| scikit-learn (L-BFGS solver) | — | 701.025 | — | 0.732 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.980 | 21.760 | 0.292 | 0.731 |
| JAX (sorted segment sum) | 6.555 | — | 0.155 | — |
| Parakeet (comprehension) | Not run on this backend | 27.992 | — | 0.306 |
| Parakeet (loop, 1T) | Not run on this backend | 21.430 | — | 0.347 |
| SciPy (scipy.sparse CSR) | — | 53.233 | — | 0.058 |
| Numba (parallel) | — | 17.124 | — | 1.112 |
| PyTorch (sparse CSR mm) | — | 21.570 | — | 0.040 |
| JAX (jit segment_sum) | — | 157.152 | — | 0.420 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.077 | 1.543 | 0.338 | 0.301 |
| JAX (batched anti-diagonals) | 3.685 | — | 0.126 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.289 | — | 0.270 |
| Numba (parallel) | — | 0.907 | — | 1.117 |
| NumPy (anti-diagonal batched) | — | 1,036.489 | — | 1.172 |
| PyTorch (anti-diagonal batched) | — | 176.144 | — | 0.185 |
| JAX (vmap + lax.scan) | — | 59.373 | — | 0.435 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.233 | 2.652 | 0.366 | 0.302 |
| JAX (jit + lax.scan) | 2.918 | 37.909 | 0.120 | 0.250 |
| NumPy (batched vectorized) | — | 382.584 | — | 0.396 |
| Numba (parallel) | — | 2.803 | — | 1.743 |
| PyTorch (batched vectorized) | — | 72.686 | — | 0.087 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.136 | 3.844 | 0.423 | 2.025 |
| Parakeet (par.map) | 0.133 | Not run on this backend | 0.252 | — |
| Parakeet (comprehension) | 0.134 | 3.979 | 0.230 | 0.198 |
| PyTorch (torch.compile) | 0.114 | — | 2.427 | — |
| PyTorch (eager) | 0.612 | — | 0.046 | — |
| JAX (jit) | 0.249 | — | 0.150 | — |
| Parakeet (par operators) | Not run on this backend | 3.674 | — | 0.207 |
| Parakeet (loop, 1T) | Not run on this backend | 3.851 | — | 0.204 |
| NumPy (broadcast) | — | 113.265 | — | 0.129 |
| Numba (parallel) | — | 5.997 | — | 0.959 |
| Numba (1T) | — | 88.133 | — | 0.336 |
| PyTorch (CPU) | — | 1,111.671 | — | 1.194 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.135 | Not run on this backend | 0.203 | — |
| Parakeet (comprehension) | 0.137 | 3.548 | 0.238 | 0.205 |
| JAX (jit) | 3.420 | — | 0.093 | — |
| Parakeet (par operators) | Not run on this backend | 3.552 | — | 0.199 |
| Parakeet (loop, 1T) | Not run on this backend | 91.313 | — | 0.282 |
| NumPy (vectorized) | — | 1,107.000 | — | 0.751 |
| Numba (parallel) | — | 6.251 | — | 0.626 |
| Numba (1T) | — | 85.504 | — | 0.291 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.317 | Not run on this backend | 0.437 | — |
| Parakeet (NumPy) | 0.320 | 1.144 | 0.415 | 0.228 |
| Parakeet (comprehension) | 0.317 | 1.115 | 0.428 | 0.244 |
| PyTorch (torch.compile) | 0.433 | — | 1.034 | — |
| JAX (jit) | 0.386 | — | 1.546 | — |
| Parakeet (par operators) | Not run on this backend | 1.200 | — | 0.231 |
| Parakeet (loop, 1T) | Not run on this backend | 19.556 | — | 0.308 |
| NumPy (broadcast) | — | 1,019.130 | — | 1.004 |
| Numba (parallel) | — | 2.732 | — | 0.542 |
| PyTorch (broadcast) | — | 360.198 | — | 0.341 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.403 | 8.062 | 0.332 | 0.422 |
| Parakeet (par.parfor) | 0.397 | Not run on this backend | 0.269 | — |
| Parakeet (comprehension) | 0.553 | 17.295 | 0.380 | 0.415 |
| PyTorch (torch.compile) | 0.266 | — | 3.100 | — |
| JAX (jit) | 1.676 | — | 0.072 | — |
| Parakeet (par operators) | Not run on this backend | 11.878 | — | 0.339 |
| Parakeet (loop, 1T) | Not run on this backend | 18.858 | — | 0.308 |
| NumPy (slicing) | — | 25.865 | — | 0.029 |
| Numba (parallel) | — | 1.708 | — | 0.568 |
| PyTorch (conv2d) | — | 38.422 | — | 0.080 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.182 | Not run on this backend | 0.379 | — |
| JAX (associative_scan) | 0.702 | — | 1.496 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.772 | — | 0.351 |
| Parakeet (SciPy lfilter) | Not run on this backend | 12.104 | — | 0.230 |
| Parakeet (1T) | Not run on this backend | 30.420 | — | 0.211 |
| SciPy (lfilter) | — | 64.910 | — | 0.065 |
| Numba (1T) | — | 22.664 | — | 0.157 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.206 | 14.570 | 0.784 | 0.526 |
| Parakeet (comprehension) | 1.222 | 14.365 | 0.687 | 0.523 |
| PyTorch (torch.compile) | 0.415 | — | 1.743 | — |
| JAX (jit) | 0.819 | — | 0.410 | — |
| Parakeet (loop, 1T) | Not run on this backend | 93.646 | — | 0.522 |
| NumPy (matmul + add.at) | — | 124.900 | — | 0.126 |
| Numba (parallel) | — | 9.283 | — | 3.175 |
| PyTorch (cdist + scatter) | — | 289.352 | — | 0.249 |
| scikit-learn (KMeans, 1 iter) | — | 54.914 | — | 0.089 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.34/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.381 | Not run on this backend | 0.445 | — |
| Parakeet (Biotite sequences to score) | 14.470 | 4.178 | 0.616 | 0.599 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.947 | — | 0.359 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.497 | — | 0.585 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.493 | — | 0.633 |
| Biopython (C PairwiseAligner) | — | 15.467 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 25.801 | — | 0.026 |
| parasail (C SIMD) | — | 13.083 | — | 0.013 |
| Numba (parallel) | — | 0.389 | — | 1.374 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.727 | Not run on this backend | 0.728 | — |
| Parakeet (list[str] to result) | 3.921 | 2.293 | 0.547 | 0.374 |
| Parakeet (pandas Arrow strings to result) | 3.963 | 1.541 | 0.315 | 0.354 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.712 | — | 0.749 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.841 | — | 0.297 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.444 | — | 0.267 |
| edlib (C++ Myers) | — | 7.230 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.888 | — | 0.006 |
| Numba (parallel) | — | 0.171 | — | 2.646 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.241 | Not run on this backend | 1.431 | — |
| PyTorch (torch.compile float32) | 0.634 | — | 2.116 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 41.074 | — | 2.215 |
| Parakeet (tiled, 1T) | Not run on this backend | 57.602 | — | 0.508 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.197 | — | 0.251 |
| RDKit (C++ BulkTanimoto) | — | 314.717 | — | 0.311 |
| Numba (parallel) | — | 2.049 | — | 0.899 |
| SciPy (cdist jaccard) | — | 8,013.573 | — | 7.828 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.668 | Not run on this backend | 3.921 | — |
| Parakeet (comprehension) | 0.705 | Not run on this backend | 4.009 | — |
| Parakeet (Biotite atoms to result) | 1.484 | Not run on this backend | 3.744 | — |
| PyTorch (batched SVD) | 1.493 | 7.551 | 0.698 | 0.069 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.046 | — | 3.393 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.001 | — | 2.884 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.419 | — | 2.383 |
| NumPy (batched SVD) | — | 27.687 | — | 0.028 |
| Biotite (batched f32) | — | 28.074 | — | 0.033 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.968 | — | 3.127 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.304 | Not run on this backend | 0.254 | — |
| PyTorch (scatter_add) | 0.723 | — | 0.024 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.386 | — | 0.327 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.581 | — | 0.241 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.830 | — | 0.228 |
| NumPy (6× bincount) | — | 33.363 | — | 0.036 |
| Numba (1T) | — | 8.028 | — | 0.277 |
| Numba (parallel) | — | 84.201 | — | 3.391 |
| PyTorch (scatter) | — | 28.398 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.134 | 2.032 | 0.563 | 0.426 |
| Parakeet (par.parfor) | 0.135 | 1.159 | 0.381 | 0.288 |
| Parakeet (NumPy) | 0.296 | 7.190 | 1.454 | 1.620 |
| Parakeet (Biotite atoms to result) | 1.400 | Not run on this backend | 6.283 | — |
| PyTorch (torch.compile) | 0.076 | — | 1.512 | — |
| JAX (jit) | 0.198 | — | 0.382 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.160 | — | 0.310 |
| NumPy (broadcast) | — | 36.992 | — | 0.047 |
| Biotite (dihedral) | — | 45.823 | — | 0.047 |
| Numba (parallel) | — | 0.394 | — | 0.980 |
| PyTorch (vectorized) | — | 13.797 | — | 0.015 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.231 | — | 5.467 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.127 | Not run on this backend | 0.411 | — |
| Parakeet (filter_pairs) | 2.797 | Not run on this backend | 0.523 | — |
| Parakeet (Biotite atoms to result) | 4.850 | 4.031 | 0.434 | 0.337 |
| PyTorch (cdist + nonzero) | 0.817 | — | 0.036 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.573 | — | 0.876 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.090 | — | 0.300 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.823 | — | 0.304 |
| Parakeet (loop, 1T) | Not run on this backend | 18.973 | — | 0.300 |
| SciPy (cKDTree.query_pairs) | — | 6.293 | — | 0.009 |
| Biotite (CellList) | — | 8.260 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 1.499 | — | 1.428 |
| SciPy (cdist full matrix) | — | 120.870 | — | 0.123 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 85.614 | 162.286 | 0.802 | 0.613 |
| Parakeet (FASTQ text pairs to result) | 135.412 | 190.533 | 0.833 | 0.630 |
| Parakeet (read comprehension) | Not run on this backend | 172.856 | — | 0.712 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 293.209 | — | 0.679 |
| Numba (parallel rolling) | — | 534.649 | — | 4.534 |
| Biotite (KmerAlphabet) | — | 5,911.182 | — | 9.646 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.744 | Not run on this backend | 0.818 | — |
| Parakeet (list[str] to result) | 6.559 | 3.662 | 0.252 | 0.217 |
| Parakeet (packed, multicore) | Not run on this backend | 1.231 | — | 0.687 |
| Parakeet (packed, 1T) | Not run on this backend | 9.552 | — | 0.586 |
| Numba (same unitig scoring, parallel) | — | 0.325 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.480 | Not run on this backend | 0.820 | — |
| Parakeet (list[str] to abundance) | 49.955 | 54.974 | 1.049 | 0.907 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 10.531 | — | 0.825 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 142.443 | — | 0.781 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 84.616 | — | 0.751 |
| Numba (parallel EC + EM) | — | 11.406 | — | 5.634 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 18.027 | 3.997 | 1.974 | 1.127 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.400 | — | 1.951 |
| Parakeet (1T) | Not run on this backend | 26.014 | — | 0.034 |
| Numba (parallel, 32T) | — | 11.341 | — | 13.355 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,192.320 | — | 2.149 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.229 | 1.695 | 0.683 | 0.754 |
| Parakeet (pandas, dense keys) | 1.177 | 2.834 | 0.470 | 1.074 |
| Parakeet (SeriesGroupBy .agg) | 1.164 | 2.926 | 0.320 | 0.638 |
| Parakeet (pandas, dynamic keys) | 9.196 | 18.723 | 0.824 | 1.216 |
| Parakeet (direct pd.DataFrame) | 9.531 | 29.182 | 0.580 | 1.189 |
| pandas (eager) | — | 21.838 | — | 0.035 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 43.646 | 82.822 | 0.959 | 1.570 |
| Parakeet (direct pd.DataFrame) | 44.633 | 81.594 | 0.822 | 1.647 |
| pandas (eager) | — | 46.117 | — | 0.047 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.739 | 22.045 | 0.727 | 1.305 |
| Parakeet (direct pd.DataFrame) | 16.696 | 25.785 | 0.507 | 0.850 |
| pandas (eager) | — | 8.256 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.946 | 1.792 | 0.325 | 0.384 |
| Parakeet (direct pd.DataFrame) | 1.592 | 3.244 | 0.210 | 0.321 |
| pandas (eager) | — | 4.993 | — | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.002 | 2.205 | 0.556 | 0.958 |
| Parakeet (direct pd.Series) | 6.175 | 2.602 | 0.403 | 0.612 |
| pandas (eager) | — | 21.229 | — | 0.032 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.818 | 5.800 | 0.540 | 0.582 |
| Parakeet (direct pd.Series) | 10.869 | 6.125 | 0.365 | 0.380 |
| pandas (eager) | — | 43.679 | — | 0.039 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.072 | 1.914 | 0.321 | 0.535 |
| Parakeet (direct pd.Series Arrow) | 1.236 | 2.356 | 0.214 | 0.302 |
| pandas (eager, object str) | — | 18.510 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 18.201 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.461 | 10.078 | 0.412 | 0.694 |
| Parakeet (direct pd.Series Float64) | 7.393 | 12.166 | 0.399 | 0.385 |
| pandas (eager) | — | 27.244 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.983 | 2.397 | 0.267 | 0.326 |
| Parakeet (direct pd.DataFrame) | 1.579 | 3.137 | 0.189 | 0.293 |
| pandas (eager) | — | 22.550 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.954 | 0.344 | 0.192 | 0.242 |
| Python class + NumPy (eager) | — | 1.524 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.351 | 2.331 | 0.165 | 0.189 |
| Parakeet (Alphabet LUT) | 1.429 | 1.132 | 0.160 | 0.215 |
| Parakeet (loop) | 0.992 | Not run on this backend | 0.168 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.546 | — | 0.230 |
| NumPy (broadcast) | — | 5.793 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 15.171 | 1.793 | 1.013 | 1.369 |
| pandas (eager) | — | 0.397 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.905 | 0.879 | 0.229 | 0.268 |
| pandas (eager) | — | 0.929 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.394 | 2.077 | 0.258 | 0.342 |
| pandas (eager) | — | 4.980 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.055 | 2.079 | 0.290 | 0.440 |
| pandas (eager) | — | 6.105 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.365 | 0.837 |
| Parakeet (comprehension) | 0.389 | 0.407 |
| Parakeet (par.* combinators) | 0.374 | 0.414 |
| Parakeet (par.map) | 0.352 | 0.398 |
| Parakeet (for loop) | 0.331 | 0.394 |
| Numba (parallel) | 0.049 | 1.061 |
| Faiss (IndexFlatL2) | 0.082 | 0.005 |
| SciPy (cKDTree) | 8.191 | 0.010 |
| scikit-learn (brute) | 1.166 | 0.020 |
| PyKeOps | 0.100 | 6.198 |
| PyTorch (cdist) | 212.140 | 0.271 |
| NumPy | 9.403 | 0.022 |
| JAX jit (blocked GEMM) | 0.582 | 0.225 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.099 | 0.423 |
| Parakeet (par.nn helpers) | 1.057 | 0.300 |
| Parakeet (comprehension) | 1.003 | 0.343 |
| Parakeet (par.* combinators) | 1.058 | 0.286 |
| Parakeet (for loop) | 0.918 | 0.309 |
| Numba (parallel) | 0.123 | 1.900 |
| PyKeOps | 0.207 | 6.345 |
| SciPy (cdist) | 1.324 | 0.009 |
| PyTorch (cdist) | 224.423 | 0.264 |
| NumPy | 10.687 | 0.011 |
| JAX jit (blocked GEMM) | 0.875 | 0.099 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.311 | 0.002 |
| Parakeet (comprehension) | 1.279 | 0.002 |
| Parakeet (par.* combinators) | 1.144 | 0.002 |
| Parakeet (par.map) | 1.292 | 0.002 |
| Parakeet (for loop) | 1.120 | 0.002 |
| Numba (parallel) | 2.904 | 0.003 |
| Faiss (IndexFlatL2) | 0.947 | 0.008 |
| SciPy (cKDTree) | 13.494 | 0.015 |
| scikit-learn (brute) | 18.598 | 0.019 |
| PyKeOps | 2.264 | 0.005 |
| PyTorch (cdist) | 235.678 | 0.243 |
| NumPy | 257.345 | 0.268 |
| JAX jit (blocked GEMM) | 5.246 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.028 | 0.010 |
| Parakeet (par.nn helpers) | 5.039 | 0.006 |
| Parakeet (comprehension) | 4.907 | 0.006 |
| Parakeet (par.* combinators) | 4.922 | 0.006 |
| Parakeet (for loop) | 4.173 | 0.006 |
| Numba (parallel) | 4.578 | 0.005 |
| PyKeOps | 4.458 | 0.007 |
| SciPy (cdist) | 85.621 | 0.083 |
| PyTorch (cdist) | 257.094 | 0.276 |
| NumPy | 304.375 | 0.321 |
| JAX jit (blocked GEMM) | 12.060 | 0.116 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.510 | 0.786 |
| Parakeet (par.nn helpers) | 1.599 | 0.755 |
| Parakeet (par.* combinators) | 1.515 | 0.908 |
| PyTorch SDPA | 664.011 | 2.143 |
| NumPy | 7.339 | 0.030 |
| JAX jit (causal SDPA) | 3.160 | 0.151 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.626 | 0.374 |
| Parakeet (par.nn helpers) | 1.522 | 0.439 |
| Parakeet (par.* combinators) | 1.530 | 0.445 |
| PyTorch (cross_entropy) | 0.573 | 0.006 |
| NumPy | 3.794 | 0.005 |
| JAX jit (blocked logsumexp) | 4.273 | 0.194 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.572 | 0.361 |
| Parakeet (comprehension) | 0.575 | 0.344 |
| Parakeet (NumPy broadcast) | 0.616 | 0.355 |
| Parakeet (for loop) | 0.584 | 0.349 |
| Numba (parallel) | 0.102 | 3.055 |
| Numba (serial) | 0.267 | 0.381 |
| PyTorch (scatter_add) | 0.459 | 0.002 |
| NumPy | 0.715 | 0.001 |
| JAX jit (segment sum) | 0.881 | 0.116 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.34 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`b62b940bdd7c`](https://github.com/iskandr/parakeet/commit/b62b940bdd7ce78dfd2909f410af393395d8d697).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.34/benchmarks)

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
| Parakeet (planned) | 0.117 | 0.704 | 0.700 | 0.595 |
| Parakeet (source order) | 0.114 | 0.604 | 0.287 | 0.195 |
| JAX jit (factored) | 0.185 | 0.683 | 0.167 | 0.117 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.082 | 0.381 | 0.488 | 0.210 |
| Parakeet (source order) | 0.676 | 0.391 | 0.376 | 0.197 |
| JAX jit (factored) | 0.146 | 0.183 | 0.146 | 0.086 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.088 | 0.333 | 0.489 | 0.229 |
| Parakeet (source order) | 0.742 | 0.748 | 0.405 | 0.210 |
| JAX jit (factored) | 0.145 | 0.485 | 0.108 | 0.070 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.169 | 1.065 | 0.955 | 0.208 |
| Parakeet (separate projections) | 0.169 | 1.114 | 1.372 | 0.212 |
| JAX jit (factored) | 0.236 | 3.344 | 3.424 | 0.070 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.092 | Not run on this backend | 0.198 | — |
| Parakeet (NVRTC) | 0.089 | Not run on this backend | 0.083 | — |
| JAX jit | 0.166 | 0.737 | 0.078 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.447 | — | 0.387 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.289 | 3.505 | 0.737 | 0.854 |
| JAX jit (sorted segment reductions) | 0.429 | 5.297 | 0.297 | 0.472 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.959 | 1.963 | 0.320 | 0.324 |
| JAX jit (rolling hyperplane JVP) | 2.582 | 8.010 | 0.123 | 0.302 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.215 | 1.732 | 0.516 | 0.703 |
| JAX jit (rolling hyperplanes) | 2.738 | 3.744 | 0.165 | 0.317 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.748 | 1.052 | 0.425 | 0.609 |
| Parakeet (Arrow input) | 4.585 | 8.541 | 0.257 | 0.244 |
| pandas Categorical | — | 0.069 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.086 | 2.193 | 0.194 | 0.181 |
| JAX jit (static dictionary) | 0.161 | 0.347 | 0.073 | 0.109 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.882 | 0.385 | 0.586 |
| JAX jit (packed gather) | 0.149 | 0.729 | 0.092 | 0.117 |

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
| Parakeet | 0.325 | 5.875 | 1.999 | 0.287 |
| PyTorch matmul | 0.029 | 75.366 | 0.164 | 0.077 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.314 | 2.961 | 1.361 | 0.271 |
| PyTorch matmul | 0.049 | 7.311 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.316 | 1.083 | 1.848 | 0.255 |
| PyTorch matmul | 0.023 | 78.646 | 0.121 | 0.080 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.315 | 1.112 | 1.230 | 0.263 |
| PyTorch matmul | 0.046 | 8.895 | 0.000 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.367 | 2.943 | 0.004 | 0.467 |
| PyTorch eager | 0.330 | 12.073 | 0.001 | 0.004 |
| torch.compile | 0.338 | 0.637 | 1.167 | 2.361 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 6.728 | 197.528 | 5.902 | 11.313 |
| PyTorch eager | 4.415 | 62.837 | 0.005 | 0.067 |
| torch.compile | 1.846 | 30.244 | 3.672 | 5.419 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.361 | 1.307 | 2.312 | 0.918 |
| PyTorch eager | 0.047 | 0.370 | 0.078 | 0.020 |
| torch.compile | 0.085 | 0.272 | 2.846 | 5.579 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.403 | 2.482 | 2.706 | 0.884 |
| xarray with CuPy | 0.479 | — | 0.216 | — |
| xarray with NumPy | — | 3.984 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.840 | 2.045 | 0.559 | 1.995 |
| xarray with CuPy | 0.702 | — | 0.113 | — |
| xarray with NumPy | — | 9.868 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.178 | 2.708 | 0.380 | 0.367 |
| CuPy sparse | 0.443 | — | 7.989 | — |
| SciPy sparse | — | 7.513 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.290 | 1.700 | 0.428 | 0.411 |
| CuPy | 1.308 | — | 5.480 | — |
| Parakeet (Arrow batch to result) | 1.502 | 2.545 | 0.002 | 0.002 |
| NumPy | — | 0.620 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.219 | 18.517 | 3.081 | 1.069 |
| CuPy | 0.728 | — | 1.000 | — |
| NumPy | — | 4.315 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.436 | 0.589 | 1.514 | 1.213 |
| CuPy | 0.681 | — | 1.614 | — |
| NumPy | — | 9.434 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.309 | 0.967 | 0.570 | 0.640 |
| CuPy | 0.399 | — | 1.005 | — |
| NumPy | — | 0.740 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.140 | 0.942 | 1.161 | 0.537 |
| CuPy | 0.229 | — | 0.262 | — |
| NumPy | — | 0.579 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.306 | 1.626 | 0.721 | 0.891 |
| CuPy | 0.652 | — | 0.084 | — |
| NumPy | — | 1.413 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.137 | 0.528 | 0.840 | 0.304 |
| CuPy | 0.092 | — | 0.237 | — |
| NumPy | — | 0.376 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.243 | 0.202 | 0.193 |
| RDKit bulk (CPU) | 0.023 | 0.041 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.209 | 9.200 | 0.009 | 0.011 |
| RDKit parse and bulk (CPU) | 4.920 | 5.496 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.34/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.150 | 0.855 | 0.511 | 0.773 |
| JAX ragged_dot | 0.218 | 5.726 | 2.489 | 0.182 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.135 | 0.532 | 0.209 | 0.259 |
| CuPy | 0.321 | — | 0.574 | — |
| NumPy | — | 1.770 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.127 | 0.232 | 0.190 | 0.213 |
| CuPy | 0.192 | — | 0.163 | — |
| NumPy | — | 1.045 | — | 0.001 |

<!-- end measurements -->
