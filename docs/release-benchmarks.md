# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.41 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.41) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.307 | 411.319 | 1.774 | 0.985 |
| Parakeet (comprehension) | 31.228 | 410.944 | 0.356 | 0.704 |
| Parakeet (par.* combinators) | 31.177 | 410.795 | 0.978 | 0.710 |
| Parakeet (par.map) | 31.215 | 410.413 | 0.354 | 0.703 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.284 | — | 0.203 | — |
| torch.compile | 18.706 | — | 8.606 | — |
| torch.compile (broadcast) | 74.790 | — | 6.848 | — |
| JAX jit | 130.346 | — | 0.502 | — |
| JAX jit (blocked GEMM) | 26.186 | 519.820 | 2.794 | 0.597 |
| Faiss (IndexFlatL2) | 17.991 | 208.757 | 0.083 | 0.353 |
| PyKeOps | 42.801 | 1,307.547 | 0.176 | 5.046 |
| Numba (parallel) | — | 1,846.963 | — | 3.173 |
| SciPy (cKDTree) | — | 3,402.351 | — | 3.903 |
| scikit-learn (brute) | — | 4,666.989 | — | 4.677 |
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
| Parakeet (NumPy style) · untiled | 7.594 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.639 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.622 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.702 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.356 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.685 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.400 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.753 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.015 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.979 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.639 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.966 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.482 | 844.216 | 2.516 | 1.668 |
| Parakeet (par.nn helpers) | 66.491 | 844.193 | 0.703 | 1.467 |
| Parakeet (comprehension) | 66.474 | 843.956 | 1.558 | 1.571 |
| Parakeet (par.* combinators) | 66.483 | 833.763 | 0.573 | 1.541 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 103.913 | — | 0.111 | — |
| torch.compile | 40.251 | — | 4.664 | — |
| torch.compile (broadcast) | 96.731 | — | 3.947 | — |
| JAX jit | 155.234 | — | 10.044 | — |
| JAX jit (blocked GEMM) | 55.616 | 3,028.124 | 2.299 | 3.014 |
| PyKeOps | 46.636 | 2,486.961 | 0.159 | 6.251 |
| Numba (parallel) | — | 2,749.996 | — | 3.931 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 22.043 | 401.368 | 4.799 | 1.017 |
| Parakeet (par.nn helpers) | 17.208 | 401.865 | 0.434 | 1.014 |
| Parakeet (par.* combinators) | 21.800 | 399.092 | 4.695 | 1.164 |
| CuPy | 129.212 | — | 5.729 | — |
| PyTorch SDPA | 13.735 | 28,947.463 | 0.021 | 30.138 |
| torch.compile | 12.797 | — | 0.138 | — |
| JAX jit | 26.426 | — | 4.422 | — |
| JAX jit (causal SDPA) | 26.426 | 3,025.457 | 0.681 | 2.638 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.516 | 7.490 | 0.540 | 0.259 |
| Parakeet (comprehension) | 13.426 | 7.174 | 0.364 | 0.246 |
| Parakeet (NumPy broadcast) | 13.425 | 7.500 | 0.326 | 0.253 |
| Parakeet (for loop) | 13.428 | 7.607 | 0.372 | 0.246 |
| CuPy | 26.387 | — | 1.041 | — |
| PyTorch (scatter_add) | 26.399 | 86.889 | 0.081 | 0.087 |
| torch.compile | 13.279 | — | 0.873 | — |
| JAX jit | 16.759 | — | 0.198 | — |
| JAX jit (segment sum) | 16.557 | 100.016 | 0.175 | 0.142 |
| Numba (parallel) | — | 11.233 | — | 1.312 |
| Numba (serial) | — | 53.116 | — | 0.563 |
| NumPy | — | 145.815 | — | 0.146 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.802 | Not run on this backend | 1.852 | — |
| Parakeet (BFS->DFS, CUDA) | 108.819 | Not run on this backend | 1.834 | — |
| XGBoost (CUDA hist, 1 tree) | 6.524 | — | 0.062 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 15.243 | — | 0.743 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.832 | — | 0.923 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 15.383 | — | 0.816 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.956 | — | 1.117 |
| scikit-learn (HistGB) | — | 165.023 | — | 0.194 |
| LightGBM (1 tree) | — | 3.647 | — | 0.588 |
| XGBoost (hist, 1 tree) | — | 2.501 | — | 0.346 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 64.166 | Not run on this backend | 0.066 | — |
| Parakeet (BFS->DFS, CUDA) | 64.166 | Not run on this backend | 0.066 | — |
| XGBoost (CUDA hist, 1 tree) | 6.211 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.509 | — | 0.008 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.676 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.646 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.515 | — | 0.004 |
| scikit-learn (HistGB) | — | 161.950 | — | 0.162 |
| LightGBM (1 tree) | — | 4.850 | — | 0.017 |
| XGBoost (hist, 1 tree) | — | 1.920 | — | 0.014 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.759 | 766.843 | 2.863 | 1.164 |
| Parakeet (par.nn helpers) | 38.796 | 766.048 | 0.269 | 1.161 |
| Parakeet (par.* combinators) | 38.916 | 769.840 | 0.723 | 1.276 |
| CuPy | 76.552 | — | 0.718 | — |
| PyTorch (cross_entropy) | 21.851 | 795.883 | 0.025 | 1.079 |
| torch.compile | 12.708 | — | 2.126 | — |
| JAX jit | 15.779 | — | 5.234 | — |
| JAX jit (blocked logsumexp) | 25.480 | 946.251 | 2.238 | 1.047 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 8.816 | 15.768 | 0.476 | 0.112 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.445 | 21.610 | 11.132 | 6.855 | 7.2e-08 | 5.9e-08 | 115 |
| Parakeet par.nn.Module FP32 | 2.706 | 21.616 | 6.995 | 7.041 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 2.239 | Not run on this backend | 10.758 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.330 | Not run on this backend | 8.169 | — | 7.7e-05 | — | 109 |
| torch.compile FP32 | 4.310 | 10.353 | 16.918 | 18.337 | 6.3e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.340 | — | 9.464 | — | 7.5e-05 | — | — |
| torch.compile SDPA TF32 | 4.396 | — | 9.641 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.291 | 12.452 | 59.715 | 0.578 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.882 | — | 19.656 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 20.394 | 72.464 | 0.035 | 0.103 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.449 | 105.653 | 10.301 | 10.384 | 1.5e-07 | 1.8e-07 | 174 |
| Parakeet par.nn.Module FP32 | 12.902 | 114.662 | 7.687 | 10.668 | 1.6e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.916 | Not run on this backend | 8.183 | — | 7.8e-05 | — | 178 |
| Parakeet par.nn.Module TF32 | 6.088 | Not run on this backend | 5.955 | — | 7.8e-05 | — | 187 |
| torch.compile FP32 | 8.856 | 49.240 | 12.874 | 8.385 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.655 | — | 9.322 | — | 7.5e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.260 | — | 9.876 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.709 | 137.275 | 83.432 | 1.174 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 6.276 | — | 26.635 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 55.471 | 427.031 | 0.071 | 0.543 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 49.958 | 419.426 | 9.233 | 13.812 | 1.7e-07 | 1.4e-07 | 230 |
| Parakeet par.nn.Module FP32 | 50.514 | 417.786 | 9.115 | 15.254 | 1.7e-07 | 1.4e-07 | 242 |
| Parakeet NumPy functional TF32 | 16.439 | Not run on this backend | 5.826 | — | 8.2e-05 (4 outlier leaves) | — | 238 |
| Parakeet par.nn.Module TF32 | 20.234 | Not run on this backend | 5.708 | — | 8.2e-05 (6 outlier leaves) | — | 252 |
| torch.compile FP32 | 46.268 | 244.941 | 16.941 | 11.141 | 1.7e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.271 | — | 15.240 | — | 8.2e-05 (4 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.950 | — | 12.195 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 47.622 | 559.317 | 83.737 | 1.487 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 21.975 | — | 29.723 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.41/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 15.407 | 0.463 |
| Parakeet TF32 PTX | 5.395 | 20.662 |
| Parakeet TF32 NVRTC | 5.616 | 11.566 |
| Parakeet TF32 nvcc | 5.705 | 17.683 |
| torch.compile FP32 | 8.648 | 14.659 |
| torch.compile TF32 | 6.998 | 9.596 |
| torch.compile SDPA TF32 | 7.071 | 9.062 |
| JAX jit FP32 | 11.588 | 82.159 |
| JAX jit TF32 | 5.768 | 25.851 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 19.678 | 1,516.930 | 0.668 | 2.319 |
| Parakeet (2D comprehension) | 15.762 | 1,453.460 | 0.436 | 1.663 |
| PyTorch (CUDA eager) | 377.250 | — | 0.424 | — |
| PyTorch (CUDA torch.compile) | 17.607 | — | 199.002 | — |
| JAX (CUDA jit) | 44.607 | — | 8.332 | — |
| Numba (parallel) | — | 1,219.690 | — | 2.117 |
| PyTorch (shifted stencil) | — | 15,107.861 | — | 14.918 |
| JAX (jit shifted stencil) | — | 3,874.159 | — | 3.705 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.091 | 448.898 | 2.701 | 1.294 |
| Parakeet (online parfor, O(N) mem) | 847.535 | 707.630 | 1.463 | 1.485 |
| PyTorch (CUDA eager) | 54.638 | — | 0.304 | — |
| PyTorch (CUDA torch.compile) | 17.383 | — | 26.603 | — |
| JAX (CUDA jit) | 14.279 | — | 5.139 | — |
| SciPy (cdist + logsumexp) | — | 25,089.547 | — | 25.285 |
| Numba (parallel online) | — | 1,181.512 | — | 2.466 |
| PyTorch (cdist + logsumexp) | — | 2,051.928 | — | 2.065 |
| JAX (jit + logsumexp) | — | 324.245 | — | 0.387 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.417 | 121.977 | 0.303 | 0.298 |
| Parakeet (NumPy vectorized) | 9.881 | 123.376 | 0.986 | 0.415 |
| PyTorch (CUDA eager) | 1,031.104 | — | 1.032 | — |
| JAX (CUDA jit) | 41.016 | — | 0.211 | — |
| NumPy (vectorized RK4) | — | 68,699.424 | — | 69.386 |
| Numba (parallel) | — | 731.462 | — | 1.162 |
| PyTorch (vectorized RK4) | — | 6,969.331 | — | 6.929 |
| JAX (jit + fori_loop) | — | 7,533.660 | — | 7.779 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 803.602 | 182.250 | 1.638 | 0.552 |
| Parakeet (par.value_and_grad) | 81.067 | 177.240 | 0.785 | 0.625 |
| Parakeet (closed-form grad) | 81.393 | 177.793 | 0.617 | 0.575 |
| PyTorch (CUDA autograd) | 42.029 | — | 0.108 | — |
| JAX (CUDA jit + value_and_grad) | 37.499 | — | 0.484 | — |
| NumPy (vectorized GD) | — | 542.897 | — | 0.547 |
| Numba (parallel) | — | 206.389 | — | 1.198 |
| PyTorch (autograd GD) | — | 395.922 | — | 0.452 |
| JAX (jit + value_and_grad) | — | 1,832.522 | — | 1.927 |
| scikit-learn (L-BFGS solver) | — | 239.020 | — | 0.237 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.347 | 7.384 | 0.360 | 0.441 |
| JAX (sorted segment sum) | 6.602 | — | 0.214 | — |
| Parakeet (comprehension) | Not run on this backend | 8.045 | — | 0.214 |
| Parakeet (loop, 1T) | Not run on this backend | 7.303 | — | 0.226 |
| SciPy (scipy.sparse CSR) | — | 55.002 | — | 0.056 |
| Numba (parallel) | — | 4.291 | — | 1.642 |
| PyTorch (sparse CSR mm) | — | 8.832 | — | 0.011 |
| JAX (jit segment_sum) | — | 129.381 | — | 0.234 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.680 | 1.844 | 0.592 | 0.180 |
| JAX (batched anti-diagonals) | 4.870 | — | 0.159 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.558 | — | 0.224 |
| Numba (parallel) | — | 1.685 | — | 0.686 |
| NumPy (anti-diagonal batched) | — | 515.887 | — | 0.521 |
| PyTorch (anti-diagonal batched) | — | 102.370 | — | 0.102 |
| JAX (vmap + lax.scan) | — | 85.499 | — | 0.330 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.187 | 0.608 | 0.757 | 0.245 |
| JAX (jit + lax.scan) | 3.706 | 39.629 | 0.163 | 0.180 |
| NumPy (batched vectorized) | — | 459.429 | — | 0.478 |
| Numba (parallel) | — | 1.572 | — | 1.018 |
| PyTorch (batched vectorized) | — | 37.447 | — | 0.038 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.184 | 6.367 | 0.469 | 2.023 |
| Parakeet (par.map) | 0.179 | Not run on this backend | 0.270 | — |
| Parakeet (comprehension) | 0.182 | 6.294 | 0.264 | 0.132 |
| PyTorch (torch.compile) | 0.182 | — | 4.069 | — |
| PyTorch (eager) | 0.760 | — | 0.053 | — |
| JAX (jit) | 0.253 | — | 0.192 | — |
| Parakeet (par operators) | Not run on this backend | 3.315 | — | 0.131 |
| Parakeet (loop, 1T) | Not run on this backend | 3.400 | — | 0.131 |
| NumPy (broadcast) | — | 120.073 | — | 0.144 |
| Numba (parallel) | — | 7.385 | — | 1.669 |
| Numba (1T) | — | 85.611 | — | 0.293 |
| PyTorch (CPU) | — | 373.709 | — | 0.382 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.188 | Not run on this backend | 0.239 | — |
| Parakeet (comprehension) | 0.181 | 3.609 | 0.274 | 0.125 |
| JAX (jit) | 4.399 | — | 0.098 | — |
| Parakeet (par operators) | Not run on this backend | 3.615 | — | 0.124 |
| Parakeet (loop, 1T) | Not run on this backend | 105.994 | — | 0.203 |
| NumPy (vectorized) | — | 1,296.793 | — | 1.324 |
| Numba (parallel) | — | 7.584 | — | 0.471 |
| Numba (1T) | — | 101.249 | — | 0.267 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.265 | Not run on this backend | 0.501 | — |
| Parakeet (NumPy) | 0.267 | 0.722 | 0.438 | 0.152 |
| Parakeet (comprehension) | 0.270 | 0.809 | 0.548 | 0.164 |
| PyTorch (torch.compile) | 0.569 | — | 1.154 | — |
| JAX (jit) | 0.489 | — | 2.092 | — |
| Parakeet (par operators) | Not run on this backend | 0.429 | — | 0.250 |
| Parakeet (loop, 1T) | Not run on this backend | 19.436 | — | 0.228 |
| NumPy (broadcast) | — | 851.370 | — | 0.854 |
| Numba (parallel) | — | 5.992 | — | 0.415 |
| PyTorch (broadcast) | — | 166.757 | — | 0.162 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.408 | 3.495 | 0.399 | 0.230 |
| Parakeet (par.parfor) | 0.376 | Not run on this backend | 0.351 | — |
| Parakeet (comprehension) | 0.377 | 3.534 | 0.361 | 0.285 |
| PyTorch (torch.compile) | 0.381 | — | 3.724 | — |
| JAX (jit) | 2.148 | — | 0.093 | — |
| Parakeet (par operators) | Not run on this backend | 3.490 | — | 0.234 |
| Parakeet (loop, 1T) | Not run on this backend | 6.135 | — | 0.264 |
| NumPy (slicing) | — | 38.307 | — | 0.038 |
| Numba (parallel) | — | 1.567 | — | 0.561 |
| PyTorch (conv2d) | — | 192.706 | — | 0.192 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.656 | Not run on this backend | 0.356 | — |
| JAX (associative_scan) | 1.158 | — | 1.028 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.505 | — | 0.433 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.632 | — | 0.409 |
| Parakeet (1T) | Not run on this backend | 27.839 | — | 0.234 |
| SciPy (lfilter) | — | 111.238 | — | 0.113 |
| Numba (1T) | — | 37.457 | — | 0.150 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.655 | 12.165 | 1.028 | 0.465 |
| Parakeet (comprehension) | 1.653 | 12.001 | 0.895 | 0.730 |
| PyTorch (torch.compile) | 0.774 | — | 2.014 | — |
| JAX (jit) | 0.930 | — | 0.458 | — |
| Parakeet (loop, 1T) | Not run on this backend | 82.326 | — | 0.330 |
| NumPy (matmul + add.at) | — | 134.676 | — | 0.138 |
| Numba (parallel) | — | 10.280 | — | 2.258 |
| PyTorch (cdist + scatter) | — | 145.590 | — | 0.101 |
| scikit-learn (KMeans, 1 iter) | — | 30.303 | — | 0.063 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.41/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.663 | Not run on this backend | 0.534 | — |
| Parakeet (Biotite sequences to score) | 11.688 | 2.346 | 0.730 | 0.372 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.463 | — | 0.270 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.958 | — | 0.714 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.165 | — | 0.573 |
| Biopython (C PairwiseAligner) | — | 13.200 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.472 | — | 0.023 |
| parasail (C SIMD) | — | 9.611 | — | 0.010 |
| Numba (parallel) | — | 0.333 | — | 1.138 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.567 | Not run on this backend | 0.647 | — |
| Parakeet (list[str] to result) | 2.217 | 0.731 | 0.636 | 0.222 |
| Parakeet (pandas Arrow strings to result) | 2.237 | 0.678 | 0.377 | 0.213 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.307 | — | 0.434 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.682 | — | 0.174 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.753 | — | 0.164 |
| edlib (C++ Myers) | — | 6.258 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.794 | — | 0.005 |
| Numba (parallel) | — | 0.138 | — | 1.764 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.203 | Not run on this backend | 1.103 | — |
| PyTorch (torch.compile float32) | 0.862 | — | 3.168 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.337 | — | 0.893 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.684 | — | 0.314 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.267 | — | 0.173 |
| RDKit (C++ BulkTanimoto) | — | 283.602 | — | 0.284 |
| Numba (parallel) | — | 1.377 | — | 0.682 |
| SciPy (cdist jaccard) | — | 7,765.857 | — | 7.774 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.576 | Not run on this backend | 5.345 | — |
| Parakeet (comprehension) | 0.657 | Not run on this backend | 5.145 | — |
| Parakeet (Biotite atoms to result) | 2.322 | Not run on this backend | 5.129 | — |
| PyTorch (batched SVD) | 2.082 | 6.566 | 0.919 | 0.011 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.412 | — | 2.458 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.441 | — | 2.179 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.977 | — | 1.609 |
| NumPy (batched SVD) | — | 24.521 | — | 0.029 |
| Biotite (batched f32) | — | 22.566 | — | 0.024 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.189 | — | 2.470 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.437 | Not run on this backend | 0.308 | — |
| PyTorch (scatter_add) | 0.977 | — | 0.038 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 4.524 | — | 0.212 |
| Parakeet (scatter, 1T) | Not run on this backend | 39.838 | — | 0.178 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.388 | — | 0.159 |
| NumPy (6× bincount) | — | 46.779 | — | 0.053 |
| Numba (1T) | — | 20.701 | — | 0.223 |
| Numba (parallel) | — | 12.641 | — | 1.748 |
| PyTorch (scatter) | — | 19.284 | — | 0.017 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.134 | 1.079 | 0.526 | 0.265 |
| Parakeet (par.parfor) | 0.142 | 0.802 | 0.392 | 0.208 |
| Parakeet (NumPy) | 0.314 | 1.632 | 2.012 | 1.068 |
| Parakeet (Biotite atoms to result) | 2.744 | Not run on this backend | 2.302 | — |
| PyTorch (torch.compile) | 0.144 | — | 2.016 | — |
| JAX (jit) | 0.243 | — | 0.438 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.166 | — | 0.210 |
| NumPy (broadcast) | — | 37.615 | — | 0.048 |
| Biotite (dihedral) | — | 38.450 | — | 0.039 |
| Numba (parallel) | — | 0.358 | — | 0.815 |
| PyTorch (vectorized) | — | 7.399 | — | 0.009 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.126 | — | 1.159 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.962 | Not run on this backend | 0.580 | — |
| Parakeet (filter_pairs) | 1.891 | Not run on this backend | 0.604 | — |
| Parakeet (Biotite atoms to result) | 4.101 | 2.197 | 0.509 | 0.263 |
| PyTorch (cdist + nonzero) | 1.065 | — | 0.046 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.772 | — | 0.765 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.011 | — | 0.219 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.889 | — | 0.209 |
| Parakeet (loop, 1T) | Not run on this backend | 18.484 | — | 0.207 |
| SciPy (cKDTree.query_pairs) | — | 5.345 | — | 0.006 |
| Biotite (CellList) | — | 6.547 | — | 0.015 |
| Numba (parallel O(N^2)) | — | 4.190 | — | 0.946 |
| SciPy (cdist full matrix) | — | 104.866 | — | 0.116 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 169.948 | 72.479 | 0.964 | 0.461 |
| Parakeet (FASTQ text pairs to result) | 201.870 | 87.541 | 0.908 | 0.428 |
| Parakeet (read comprehension) | Not run on this backend | 77.229 | — | 0.541 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 425.707 | — | 0.810 |
| Numba (parallel rolling) | — | 588.329 | — | 3.179 |
| Biotite (KmerAlphabet) | — | 3,997.747 | — | 4.072 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.434 | Not run on this backend | 1.040 | — |
| Parakeet (list[str] to result) | 8.348 | 1.662 | 0.306 | 0.134 |
| Parakeet (packed, multicore) | Not run on this backend | 0.566 | — | 0.473 |
| Parakeet (packed, 1T) | Not run on this backend | 10.250 | — | 0.391 |
| Numba (same unitig scoring, parallel) | — | 0.580 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.129 | Not run on this backend | 1.092 | — |
| Parakeet (list[str] to abundance) | 29.191 | 18.326 | 1.074 | 0.670 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.759 | — | 0.636 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 116.397 | — | 0.642 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 79.878 | — | 0.563 |
| Numba (parallel EC + EM) | — | 9.740 | — | 3.963 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.691 | 1.723 | 2.746 | 1.116 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.759 | — | 1.432 |
| Parakeet (1T) | Not run on this backend | 21.803 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.998 | — | 9.889 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,864.738 | — | 1.871 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.643 | 1.023 | 1.412 | 0.562 |
| Parakeet (pandas, dense keys) | 2.728 | 1.148 | 0.741 | 0.479 |
| Parakeet (SeriesGroupBy .agg) | 2.720 | 1.154 | 0.563 | 0.372 |
| Parakeet (pandas, dynamic keys) | 4.433 | 1.859 | 1.339 | 0.640 |
| Parakeet (direct pd.DataFrame) | 4.907 | 2.248 | 0.890 | 0.549 |
| pandas (eager) | — | 14.352 | — | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.841 | 2.250 | 1.689 | 0.921 |
| Parakeet (direct pd.DataFrame) | 6.492 | 2.676 | 1.215 | 0.916 |
| pandas (eager) | — | 25.841 | — | 0.028 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.429 | 1.440 | 1.166 | 0.594 |
| Parakeet (direct pd.DataFrame) | 10.032 | 2.850 | 1.095 | 0.586 |
| pandas (eager) | — | 8.259 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.598 | 1.211 | 0.393 | 0.164 |
| Parakeet (direct pd.DataFrame) | 3.386 | 1.832 | 0.371 | 0.162 |
| pandas (eager) | — | 4.895 | — | 0.005 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.512 | 1.762 | 1.293 | 0.499 |
| Parakeet (direct pd.Series) | 4.747 | 1.942 | 0.706 | 0.441 |
| pandas (eager) | — | 21.587 | — | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.248 | 4.217 | 0.999 | 0.266 |
| Parakeet (direct pd.Series) | 8.341 | 4.357 | 0.584 | 0.265 |
| pandas (eager) | — | 32.339 | — | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.659 | 0.708 | 0.540 | 0.199 |
| Parakeet (direct pd.Series Arrow) | 2.956 | 0.891 | 0.281 | 0.198 |
| pandas (eager, object str) | — | 17.874 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.271 | — | 0.019 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.810 | 4.515 | 0.700 | 0.299 |
| Parakeet (direct pd.Series Float64) | 10.302 | 5.119 | 0.574 | 0.300 |
| pandas (eager) | — | 22.691 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.288 | 1.083 | 0.512 | 0.207 |
| Parakeet (direct pd.DataFrame) | 3.135 | 1.509 | 0.411 | 0.207 |
| pandas (eager) | — | 18.676 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.717 | 0.160 | 0.486 | 0.132 |
| Python class + NumPy (eager) | — | 2.599 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.156 | 1.885 | 0.337 | 0.110 |
| Parakeet (Alphabet LUT) | 3.195 | 0.551 | 0.189 | 0.108 |
| Parakeet (loop) | 2.635 | Not run on this backend | 0.198 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.196 | — | 0.145 |
| NumPy (broadcast) | — | 7.203 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.947 | 0.288 | 1.542 | 0.881 |
| pandas (eager) | — | 0.359 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.874 | 0.463 | 0.269 | 0.156 |
| pandas (eager) | — | 1.319 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.161 | 0.921 | 0.321 | 0.152 |
| pandas (eager) | — | 5.510 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.440 | 0.654 | 0.527 | 0.377 |
| pandas (eager) | — | 3.088 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.212 | 0.505 |
| Parakeet (comprehension) | 0.193 | 0.291 |
| Parakeet (par.* combinators) | 0.193 | 0.297 |
| Parakeet (par.map) | 0.189 | 0.292 |
| Parakeet (for loop) | 0.192 | 0.300 |
| Numba (parallel) | 0.088 | 0.863 |
| Faiss (IndexFlatL2) | 0.050 | 0.002 |
| SciPy (cKDTree) | 2.280 | 0.004 |
| scikit-learn (brute) | 3.312 | 0.010 |
| PyKeOps | 0.065 | 3.783 |
| PyTorch (cdist) | 69.117 | 0.064 |
| NumPy | 7.180 | 0.009 |
| JAX jit (blocked GEMM) | 1.310 | 0.102 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.023 | 0.823 |
| Parakeet (par.nn helpers) | 0.995 | 0.629 |
| Parakeet (comprehension) | 0.996 | 0.734 |
| Parakeet (par.* combinators) | 1.013 | 0.704 |
| Parakeet (for loop) | 0.582 | 0.208 |
| Numba (parallel) | 5.993 | 1.127 |
| PyKeOps | 5.999 | 3.817 |
| SciPy (cdist) | 1.337 | 0.008 |
| PyTorch (cdist) | 83.763 | 0.105 |
| NumPy | 7.733 | 0.008 |
| JAX jit (blocked GEMM) | 0.470 | 0.054 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.870 | 0.032 |
| Parakeet (comprehension) | 0.879 | 0.002 |
| Parakeet (par.* combinators) | 0.880 | 0.002 |
| Parakeet (par.map) | 0.871 | 0.001 |
| Parakeet (for loop) | 0.974 | 0.001 |
| Numba (parallel) | 3.457 | 0.008 |
| Faiss (IndexFlatL2) | 0.657 | 0.007 |
| SciPy (cKDTree) | 9.521 | 0.010 |
| scikit-learn (brute) | 119.233 | 0.120 |
| PyKeOps | 8.001 | 0.007 |
| PyTorch (cdist) | 88.556 | 0.094 |
| NumPy | 303.094 | 0.307 |
| JAX jit (blocked GEMM) | 3.298 | 0.063 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.218 | 0.004 |
| Parakeet (par.nn helpers) | 3.406 | 0.004 |
| Parakeet (comprehension) | 3.246 | 0.004 |
| Parakeet (par.* combinators) | 3.241 | 0.004 |
| Parakeet (for loop) | 3.466 | 0.004 |
| Numba (parallel) | 4.687 | 0.011 |
| PyKeOps | 4.454 | 0.006 |
| SciPy (cdist) | 72.434 | 0.075 |
| PyTorch (cdist) | 109.654 | 0.148 |
| NumPy | 328.516 | 0.332 |
| JAX jit (blocked GEMM) | 4.018 | 0.110 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.337 | 0.600 |
| Parakeet (par.nn helpers) | 1.102 | 0.603 |
| Parakeet (par.* combinators) | 1.087 | 0.744 |
| PyTorch SDPA | 164.822 | 0.430 |
| NumPy | 4.800 | 0.064 |
| JAX jit (causal SDPA) | 0.916 | 0.105 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.620 | 0.402 |
| Parakeet (par.nn helpers) | 1.650 | 0.399 |
| Parakeet (par.* combinators) | 1.667 | 0.513 |
| PyTorch (cross_entropy) | 11.999 | 0.013 |
| NumPy | 2.377 | 0.017 |
| JAX jit (blocked logsumexp) | 1.854 | 0.116 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.455 | 0.254 |
| Parakeet (comprehension) | 0.445 | 0.239 |
| Parakeet (NumPy broadcast) | 0.455 | 0.246 |
| Parakeet (for loop) | 0.452 | 0.241 |
| Numba (parallel) | 17.998 | 1.521 |
| Numba (serial) | 0.291 | 0.303 |
| PyTorch (scatter_add) | 0.526 | 0.001 |
| NumPy | 0.743 | 0.001 |
| JAX jit (segment sum) | 0.418 | 0.063 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.41 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`9dcd581205bc`](https://github.com/iskandr/parakeet/commit/9dcd581205bce774d00eabf2d5a67a3cc656f985).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.41/benchmarks)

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
| Parakeet (planned) | 0.149 | 0.440 | 0.861 | 0.388 |
| Parakeet (source order) | 0.148 | 0.437 | 0.355 | 0.160 |
| JAX jit (factored) | 0.116 | 0.645 | 0.188 | 0.134 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.122 | 0.404 | 0.627 | 0.129 |
| Parakeet (source order) | 0.883 | 0.219 | 0.490 | 0.115 |
| JAX jit (factored) | 0.096 | 0.078 | 0.183 | 0.040 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.124 | 0.325 | 0.630 | 0.148 |
| Parakeet (source order) | 0.715 | 0.336 | 0.544 | 0.133 |
| JAX jit (factored) | 0.100 | 0.279 | 0.128 | 0.053 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.230 | 0.553 | 1.226 | 0.180 |
| Parakeet (separate projections) | 0.235 | 0.554 | 1.801 | 0.170 |
| JAX jit (factored) | 0.313 | 1.772 | 5.668 | 0.063 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.126 | Not run on this backend | 0.382 | — |
| Parakeet (NVRTC) | 0.122 | Not run on this backend | 0.114 | — |
| JAX jit | 0.179 | 0.230 | 0.103 | 0.012 |
| Parakeet (CPU) | Not run on this backend | 0.270 | — | 0.254 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.438 | 1.978 | 0.919 | 0.550 |
| JAX jit (sorted segment reductions) | 0.523 | 5.460 | 0.337 | 0.197 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.624 | 1.701 | 0.387 | 0.281 |
| JAX jit (rolling hyperplane JVP) | 3.019 | 4.547 | 0.148 | 0.192 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.665 | 1.736 | 0.607 | 0.517 |
| JAX jit (rolling hyperplanes) | 3.213 | 1.629 | 0.161 | 0.141 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.001 | 0.341 | 0.569 | 0.456 |
| Parakeet (Arrow input) | 1.723 | 0.664 | 0.438 | 0.258 |
| pandas Categorical | — | 0.068 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.123 | 0.162 | 0.206 | 0.103 |
| JAX jit (static dictionary) | 0.104 | 0.135 | 0.207 | 0.127 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.212 | 0.546 | 0.421 | 0.308 |
| JAX jit (packed gather) | 0.115 | 0.304 | 0.101 | 0.052 |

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
| Parakeet | 0.493 | 1.135 | 2.496 | 0.320 |
| PyTorch matmul | 0.047 | 41.748 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.502 | 0.595 | 1.765 | 0.586 |
| PyTorch matmul | 0.075 | 9.912 | 0.000 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.505 | 0.867 | 2.432 | 0.236 |
| PyTorch matmul | 0.037 | 0.158 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.508 | 0.576 | 1.607 | 0.430 |
| PyTorch matmul | 0.071 | 0.081 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.726 | 1.165 | 0.006 | 0.359 |
| PyTorch eager | 0.516 | 1.089 | 0.001 | 0.001 |
| torch.compile | 0.569 | 0.406 | 1.512 | 1.705 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.538 | 16.999 | 9.819 | 5.046 |
| PyTorch eager | 6.759 | 10.192 | 0.007 | 0.013 |
| torch.compile | 3.008 | 5.052 | 11.085 | 5.019 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.536 | 0.819 | 3.397 | 0.763 |
| PyTorch eager | 0.079 | 0.115 | 0.102 | 0.021 |
| torch.compile | 0.192 | 0.148 | 6.227 | 13.788 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.570 | 1.188 | 3.416 | 0.605 |
| xarray with CuPy | 0.716 | — | 0.376 | — |
| xarray with NumPy | — | 5.523 | — | 0.008 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.829 | 1.119 | 0.676 | 0.451 |
| xarray with CuPy | 1.020 | — | 0.152 | — |
| xarray with NumPy | — | 7.779 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.275 | 0.980 | 0.490 | 0.266 |
| CuPy sparse | 0.721 | — | 10.197 | — |
| SciPy sparse | — | 6.240 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.307 | 0.500 | 0.559 | 0.321 |
| CuPy | 2.179 | — | 7.078 | — |
| Parakeet (Arrow batch to result) | 2.190 | 1.131 | 0.003 | 0.001 |
| NumPy | — | 0.619 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.431 | 5.146 | 3.986 | 0.721 |
| CuPy | 1.166 | — | 1.221 | — |
| NumPy | — | 3.538 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.643 | 0.374 | 2.250 | 0.831 |
| CuPy | 1.103 | — | 1.938 | — |
| NumPy | — | 3.426 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.386 | 0.385 | 0.742 | 0.590 |
| CuPy | 0.651 | — | 1.230 | — |
| NumPy | — | 0.684 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.235 | 0.402 | 1.270 | 0.472 |
| CuPy | 0.402 | — | 0.340 | — |
| NumPy | — | 0.520 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.406 | 0.768 | 0.998 | 0.802 |
| CuPy | 1.097 | — | 0.110 | — |
| NumPy | — | 1.244 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.256 | 0.160 | 1.088 | 0.278 |
| CuPy | 0.157 | — | 0.287 | — |
| NumPy | — | 0.395 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 0.030 | 0.237 | 0.116 |
| RDKit bulk (CPU) | 0.036 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 12.430 | 7.725 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.457 | 4.885 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.41/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.252 | 0.309 | 0.599 | 0.381 |
| JAX ragged_dot | 0.246 | 2.768 | 3.728 | 0.068 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.234 | 0.193 | 0.248 | 0.151 |
| CuPy | 0.528 | — | 0.661 | — |
| NumPy | — | 1.571 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.218 | 0.158 | 0.220 | 0.119 |
| CuPy | 0.328 | — | 0.203 | — |
| NumPy | — | 0.704 | — | 0.001 |

<!-- end measurements -->
