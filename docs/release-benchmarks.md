# Release benchmarks

<a id="overview"></a>

Parakeet v1.40.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.40.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.617 | 443.525 | 0.739 | 1.067 |
| Parakeet (comprehension) | 29.626 | 426.816 | 0.614 | 0.859 |
| Parakeet (par.* combinators) | 31.615 | 367.115 | 0.627 | 0.778 |
| Parakeet (par.map) | 30.004 | 417.490 | 0.262 | 0.842 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.107 | — | 0.279 | — |
| torch.compile | 18.851 | — | 6.330 | — |
| torch.compile (broadcast) | 75.826 | — | 6.987 | — |
| JAX jit | 130.200 | — | 0.388 | — |
| JAX jit (blocked GEMM) | 26.171 | 685.615 | 2.423 | 1.161 |
| Faiss (IndexFlatL2) | 20.322 | 1,715.012 | 0.107 | 1.599 |
| PyKeOps | 42.689 | 1,260.934 | 0.201 | 7.827 |
| Numba (parallel) | — | 1,636.270 | — | 2.783 |
| SciPy (cKDTree) | — | 3,038.264 | — | 3.027 |
| scikit-learn (brute) | — | 10,644.582 | — | 10.566 |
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
| Parakeet (NumPy style) · untiled | 0.480 | — | 4,096.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.217 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 0.590 | — | 4,108.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.238 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 1.271 | — | 16,384.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.296 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 1.367 | — | 16,396.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.311 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 3.514 | — | 65,536.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.509 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.148 | — | 40,903.5 | 0.0 |
| Parakeet (combinators) · tiled | 0.523 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.219 | 1,226.086 | 1.888 | 1.777 |
| Parakeet (par.nn helpers) | 68.209 | 1,270.182 | 0.364 | 1.514 |
| Parakeet (comprehension) | 68.324 | 1,853.697 | 0.988 | 2.145 |
| Parakeet (par.* combinators) | 68.208 | 1,317.386 | 0.352 | 1.667 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 103.676 | — | 0.105 | — |
| torch.compile | 40.108 | — | 4.216 | — |
| torch.compile (broadcast) | 97.674 | — | 3.671 | — |
| JAX jit | 155.245 | — | 5.755 | — |
| JAX jit (blocked GEMM) | 55.546 | 4,631.918 | 1.457 | 5.157 |
| PyKeOps | 46.500 | 2,442.998 | 0.148 | 8.577 |
| Numba (parallel) | — | 2,363.024 | — | 4.324 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 19.950 | 2,744.105 | 2.524 | 3.172 |
| Parakeet (par.nn helpers) | 19.913 | 2,754.413 | 0.269 | 3.025 |
| Parakeet (par.* combinators) | 20.027 | 51,322.688 | 0.347 | 51.282 |
| CuPy | 129.042 | — | 5.027 | — |
| PyTorch SDPA | 13.023 | 106,898.762 | 0.069 | 96.963 |
| torch.compile | 13.094 | — | 0.129 | — |
| JAX jit | 26.494 | — | 3.247 | — |
| JAX jit (causal SDPA) | 26.492 | 1,961.749 | 0.546 | 2.043 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.365 | 25.307 | 0.438 | 0.394 |
| Parakeet (comprehension) | 13.504 | 27.162 | 0.403 | 0.369 |
| Parakeet (NumPy broadcast) | 13.503 | 25.532 | 0.293 | 0.377 |
| Parakeet (for loop) | 13.505 | 25.552 | 0.338 | 0.355 |
| CuPy | 26.354 | — | 0.931 | — |
| PyTorch (scatter_add) | 26.332 | 74.059 | 0.072 | 0.150 |
| torch.compile | 13.229 | — | 1.126 | — |
| JAX jit | 13.164 | — | 0.187 | — |
| JAX jit (segment sum) | 25.383 | 80.775 | 0.167 | 0.225 |
| Numba (parallel) | — | 30.327 | — | 3.348 |
| Numba (serial) | — | 50.110 | — | 0.493 |
| NumPy | — | 135.811 | — | 0.133 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 103.320 | Not run on this backend | 1.765 | — |
| Parakeet (BFS->DFS, CUDA) | 101.253 | Not run on this backend | 1.468 | — |
| XGBoost (CUDA hist, 1 tree) | 8.347 | — | 0.081 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 14.006 | — | 0.553 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 13.560 | — | 0.608 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 12.748 | — | 0.624 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.958 | — | 0.659 |
| scikit-learn (HistGB) | — | 78.374 | — | 0.150 |
| LightGBM (1 tree) | — | 16.906 | — | 0.045 |
| XGBoost (hist, 1 tree) | — | 8.697 | — | 0.022 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 60.855 | Not run on this backend | 0.061 | — |
| Parakeet (BFS->DFS, CUDA) | 59.783 | Not run on this backend | 0.060 | — |
| XGBoost (CUDA hist, 1 tree) | 9.901 | — | 0.014 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 5.407 | — | 0.006 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.185 | — | 0.005 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.247 | — | 0.006 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.199 | — | 0.005 |
| scikit-learn (HistGB) | — | 71.375 | — | 0.085 |
| LightGBM (1 tree) | — | 16.389 | — | 0.030 |
| XGBoost (hist, 1 tree) | — | 6.991 | — | 0.016 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.613 | 2,347.676 | 1.685 | 2.614 |
| Parakeet (par.nn helpers) | 37.625 | 2,271.155 | 0.260 | 2.481 |
| Parakeet (par.* combinators) | 37.555 | 2,247.118 | 0.612 | 2.457 |
| CuPy | 76.572 | — | 0.637 | — |
| PyTorch (cross_entropy) | 21.762 | 1,005.410 | 0.031 | 1.001 |
| torch.compile | 13.095 | — | 2.071 | — |
| JAX jit | 17.378 | — | 4.837 | — |
| JAX jit (blocked logsumexp) | 25.315 | 2,465.933 | 0.866 | 2.497 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.711 | 91.726 | 0.618 | 0.204 | 0 | 0 | — |
| Parakeet functional FP32 | 5.335 | 36.874 | 10.365 | 6.892 | 7.5e-08 | 9.9e-08 | 68 |
| Parakeet functional TF32 | 4.120 | Not run on this backend | 11.093 | — | 7.6e-05 | — | 76 |
| Parakeet nn.Module TF32 | 5.617 | Not run on this backend | 12.170 | — | 7.7e-05 | — | 91 |
| torch.compile FP32 | 3.042 | 76.110 | 14.053 | 24.879 | 7.2e-08 | 1e-07 | — |
| torch.compile TF32 | 3.101 | — | 5.305 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.190 | — | 8.568 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.664 | 30.045 | 16.336 | 1.187 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.554 | — | 5.660 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | Not run on this backend | 45.864 | — | 7.155 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.850 | 435.167 | 0.030 | 0.592 | 0 | 0 | — |
| Parakeet functional FP32 | 27.134 | 357.014 | 11.090 | 16.045 | 2.3e-07 | 1.8e-07 | 163 |
| Parakeet functional TF32 | 11.016 | Not run on this backend | 13.496 | — | 7.8e-05 | — | 179 |
| Parakeet nn.Module TF32 | 12.600 | Not run on this backend | 12.401 | — | 7.8e-05 | — | 215 |
| torch.compile FP32 | 8.404 | 312.611 | 11.184 | 12.287 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.110 | — | 8.521 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 5.188 | — | 9.220 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.304 | 244.723 | 25.199 | 1.213 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.842 | — | 7.191 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | Not run on this backend | 409.916 | — | 16.635 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.777 | 1,565.872 | 0.071 | 1.805 | 0 | 0 | — |
| Parakeet functional FP32 | 101.482 | 1,651.368 | 16.859 | 32.319 | 2.4e-07 | 1.2e-07 | 245 |
| Parakeet functional TF32 | 29.370 | Not run on this backend | 9.880 | — | 8.1e-05 (6 outlier leaves) | — | 257 |
| Parakeet nn.Module TF32 | 32.570 | Not run on this backend | 16.074 | — | 8.1e-05 (5 outlier leaves) | — | 311 |
| torch.compile FP32 | 45.201 | 1,141.079 | 15.496 | 17.255 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 17.969 | — | 11.753 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.370 | — | 12.087 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 47.695 | 1,114.879 | 29.523 | 2.390 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 22.061 | — | 8.506 | — | 8.1e-05 (5 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | Not run on this backend | 1,864.933 | — | 35.030 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.40.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.900 | 0.689 |
| Parakeet TF32 PTX | 14.611 | 31.611 |
| Parakeet TF32 NVRTC | 11.783 | 26.631 |
| Parakeet TF32 nvcc | 12.079 | 26.378 |
| torch.compile FP32 | 8.534 | 16.117 |
| torch.compile TF32 | 5.605 | 8.904 |
| torch.compile SDPA TF32 | 6.120 | 9.205 |
| JAX jit FP32 | 12.612 | 33.980 |
| JAX jit TF32 | 7.604 | 9.809 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 38.321 | 1,194.863 | 0.492 | 2.535 |
| Parakeet (2D comprehension) | 25.463 | 977.930 | 0.342 | 1.194 |
| PyTorch (CUDA eager) | 377.319 | — | 0.486 | — |
| PyTorch (CUDA torch.compile) | 16.356 | — | 123.207 | — |
| JAX (CUDA jit) | 47.412 | — | 7.558 | — |
| Numba (parallel) | — | 938.417 | — | 1.745 |
| PyTorch (shifted stencil) | — | 12,992.385 | — | 13.209 |
| JAX (jit shifted stencil) | — | 1,991.170 | — | 3.073 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 28.739 | 717.747 | 2.064 | 1.243 |
| Parakeet (online parfor, O(N) mem) | 1,174.924 | 1,162.658 | 1.507 | 1.406 |
| PyTorch (CUDA eager) | 54.886 | — | 0.357 | — |
| PyTorch (CUDA torch.compile) | 16.423 | — | 27.618 | — |
| JAX (CUDA jit) | 14.671 | — | 5.224 | — |
| SciPy (cdist + logsumexp) | — | 22,017.498 | — | 22.063 |
| Numba (parallel online) | — | 1,061.941 | — | 3.040 |
| PyTorch (cdist + logsumexp) | — | 2,694.446 | — | 2.963 |
| JAX (jit + logsumexp) | — | 1,187.882 | — | 1.287 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.669 | 611.857 | 0.298 | 0.834 |
| Parakeet (NumPy vectorized) | 9.940 | 607.888 | 0.503 | 0.935 |
| PyTorch (CUDA eager) | 1,032.506 | — | 1.033 | — |
| JAX (CUDA jit) | 41.520 | — | 0.226 | — |
| NumPy (vectorized RK4) | — | 43,558.871 | — | 37.058 |
| Numba (parallel) | — | 585.874 | — | 1.220 |
| PyTorch (vectorized RK4) | — | 33,342.558 | — | 37.224 |
| JAX (jit + fori_loop) | — | 5,271.653 | — | 5.463 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 20,841.873 | 688.615 | 22.488 | 0.933 |
| Parakeet (par.value_and_grad) | 75.794 | 1,943.302 | 0.887 | 2.426 |
| Parakeet (closed-form grad) | 74.313 | 2,096.161 | 0.844 | 2.352 |
| PyTorch (CUDA autograd) | 41.979 | — | 0.113 | — |
| JAX (CUDA jit + value_and_grad) | 37.669 | — | 0.434 | — |
| NumPy (vectorized GD) | — | 2,180.203 | — | 2.357 |
| Numba (parallel) | — | 831.051 | — | 2.119 |
| PyTorch (autograd GD) | — | 3,893.264 | — | 4.427 |
| JAX (jit + value_and_grad) | — | 3,863.371 | — | 3.336 |
| scikit-learn (L-BFGS solver) | — | 530.151 | — | 0.520 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.495 | 26.278 | 0.359 | 0.527 |
| JAX (sorted segment sum) | 6.763 | — | 0.188 | — |
| Parakeet (comprehension) | Not run on this backend | 20.480 | — | 0.306 |
| Parakeet (loop, 1T) | Not run on this backend | 20.162 | — | 0.308 |
| SciPy (scipy.sparse CSR) | — | 57.301 | — | 0.056 |
| Numba (parallel) | — | 32.140 | — | 1.029 |
| PyTorch (sparse CSR mm) | — | 80.844 | — | 0.099 |
| JAX (jit segment_sum) | — | 164.592 | — | 0.403 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.790 | 1.719 | 0.360 | 0.248 |
| JAX (batched anti-diagonals) | 4.950 | — | 0.159 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.369 | — | 0.229 |
| Numba (parallel) | — | 1.855 | — | 1.028 |
| NumPy (anti-diagonal batched) | — | 1,023.952 | — | 1.010 |
| PyTorch (anti-diagonal batched) | — | 718.308 | — | 0.649 |
| JAX (vmap + lax.scan) | — | 58.481 | — | 0.385 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.574 | 2.862 | 0.402 | 0.259 |
| JAX (jit + lax.scan) | 3.921 | 35.471 | 0.146 | 0.223 |
| NumPy (batched vectorized) | — | 362.757 | — | 0.378 |
| Numba (parallel) | — | 2.868 | — | 1.456 |
| PyTorch (batched vectorized) | — | 159.689 | — | 0.166 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.353 | 4.175 | 0.375 | 1.970 |
| Parakeet (par.map) | 0.353 | Not run on this backend | 0.299 | — |
| Parakeet (comprehension) | 0.352 | 4.349 | 0.287 | 0.217 |
| PyTorch (torch.compile) | 0.145 | — | 3.632 | — |
| PyTorch (eager) | 0.755 | — | 0.060 | — |
| JAX (jit) | 0.351 | — | 0.179 | — |
| Parakeet (par operators) | Not run on this backend | 4.288 | — | 0.226 |
| Parakeet (loop, 1T) | Not run on this backend | 6.614 | — | 0.225 |
| NumPy (broadcast) | — | 118.929 | — | 0.162 |
| Numba (parallel) | — | 3.338 | — | 1.099 |
| Numba (1T) | — | 90.782 | — | 0.367 |
| PyTorch (CPU) | — | 915.753 | — | 1.080 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.247 | Not run on this backend | 0.268 | — |
| Parakeet (comprehension) | 0.243 | 3.957 | 0.306 | 0.211 |
| JAX (jit) | 4.540 | — | 0.127 | — |
| Parakeet (par operators) | Not run on this backend | 3.995 | — | 0.203 |
| Parakeet (loop, 1T) | Not run on this backend | 90.219 | — | 0.277 |
| NumPy (vectorized) | — | 1,104.228 | — | 0.994 |
| Numba (parallel) | — | 6.875 | — | 0.613 |
| Numba (1T) | — | 80.683 | — | 0.279 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.272 | Not run on this backend | 0.263 | — |
| Parakeet (NumPy) | 2.507 | 19.266 | 2.009 | 0.518 |
| Parakeet (comprehension) | 9.362 | 3.950 | 2.078 | 0.252 |
| PyTorch (torch.compile) | 0.435 | — | 1.244 | — |
| JAX (jit) | 0.485 | — | 1.978 | — |
| Parakeet (par operators) | Not run on this backend | 2.882 | — | 0.198 |
| Parakeet (loop, 1T) | Not run on this backend | 56.952 | — | 0.283 |
| NumPy (broadcast) | — | 974.543 | — | 0.973 |
| Numba (parallel) | — | 2.674 | — | 0.552 |
| PyTorch (broadcast) | — | 288.141 | — | 0.280 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.071 | 18.027 | 0.549 | 0.398 |
| Parakeet (par.parfor) | 0.649 | Not run on this backend | 0.334 | — |
| Parakeet (comprehension) | 1.010 | 15.645 | 0.352 | 0.320 |
| PyTorch (torch.compile) | 0.339 | — | 4.143 | — |
| JAX (jit) | 2.190 | — | 0.075 | — |
| Parakeet (par operators) | Not run on this backend | 11.596 | — | 0.277 |
| Parakeet (loop, 1T) | Not run on this backend | 56.670 | — | 0.320 |
| NumPy (slicing) | — | 25.981 | — | 0.034 |
| Numba (parallel) | — | 8.850 | — | 0.529 |
| PyTorch (conv2d) | — | 64.005 | — | 0.113 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.728 | Not run on this backend | 0.285 | — |
| JAX (associative_scan) | 1.226 | — | 0.885 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.086 | — | 0.221 |
| Parakeet (SciPy lfilter) | Not run on this backend | 16.464 | — | 0.249 |
| Parakeet (1T) | Not run on this backend | 32.652 | — | 0.220 |
| SciPy (lfilter) | — | 64.783 | — | 0.062 |
| Numba (1T) | — | 25.534 | — | 0.326 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 5.038 | 39.554 | 0.849 | 0.542 |
| Parakeet (comprehension) | 5.010 | 19.321 | 0.734 | 0.549 |
| PyTorch (torch.compile) | 0.522 | — | 2.186 | — |
| JAX (jit) | 0.989 | — | 0.498 | — |
| Parakeet (loop, 1T) | Not run on this backend | 297.906 | — | 0.516 |
| NumPy (matmul + add.at) | — | 129.349 | — | 0.132 |
| Numba (parallel) | — | 11.628 | — | 3.150 |
| PyTorch (cdist + scatter) | — | 232.130 | — | 0.216 |
| scikit-learn (KMeans, 1 iter) | — | 52.084 | — | 0.126 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.40.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.175 | Not run on this backend | 0.496 | — |
| Parakeet (Biotite sequences to score) | 27.117 | 3.309 | 0.658 | 0.330 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.647 | — | 0.242 |
| Parakeet (traceback, multicore) | Not run on this backend | 2.100 | — | 0.366 |
| Parakeet (traceback, 1T) | Not run on this backend | 13.631 | — | 0.349 |
| Biopython (C PairwiseAligner) | — | 10.161 | — | 0.011 |
| Biotite (Cython align_optimal) | — | 17.397 | — | 0.019 |
| parasail (C SIMD) | — | 8.118 | — | 0.008 |
| Numba (parallel) | — | 1.161 | — | 0.837 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.809 | Not run on this backend | 0.599 | — |
| Parakeet (list[str] to result) | 45.701 | 1.572 | 0.575 | 0.194 |
| Parakeet (pandas Arrow strings to result) | 45.445 | 1.337 | 0.375 | 0.185 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.933 | — | 0.473 |
| Parakeet (Myers, 1T) | Not run on this backend | 2.941 | — | 0.164 |
| Parakeet (naive DP, multicore) | Not run on this backend | 5.779 | — | 0.179 |
| edlib (C++ Myers) | — | 4.216 | — | 0.004 |
| rapidfuzz (C++ SIMD) | — | 3.188 | — | 0.003 |
| Numba (parallel) | — | 0.638 | — | 1.793 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.859 | Not run on this backend | 1.634 | — |
| PyTorch (torch.compile float32) | 0.811 | — | 4.358 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 6.677 | — | 1.779 |
| Parakeet (tiled, 1T) | Not run on this backend | 24.477 | — | 0.346 |
| Parakeet (naive loop, 1T) | Not run on this backend | 68.098 | — | 0.206 |
| RDKit (C++ BulkTanimoto) | — | 200.223 | — | 0.199 |
| Numba (parallel) | — | 2.228 | — | 0.529 |
| SciPy (cdist jaccard) | — | 6,390.325 | — | 6.386 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.620 | Not run on this backend | 4.616 | — |
| Parakeet (comprehension) | 1.738 | Not run on this backend | 4.648 | — |
| Parakeet (Biotite atoms to result) | 2.915 | Not run on this backend | 5.000 | — |
| PyTorch (batched SVD) | 1.921 | 8.501 | 0.879 | 0.053 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.266 | — | 1.836 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.233 | — | 1.960 |
| Parakeet (naive loop, 1T) | Not run on this backend | 8.213 | — | 1.250 |
| NumPy (batched SVD) | — | 18.272 | — | 0.019 |
| Biotite (batched f32) | — | 16.673 | — | 0.018 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.043 | — | 1.757 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.582 | Not run on this backend | 0.311 | — |
| PyTorch (scatter_add) | 0.969 | — | 0.052 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 24.094 | — | 0.247 |
| Parakeet (scatter, 1T) | Not run on this backend | 23.815 | — | 0.165 |
| Parakeet (naive loop, 1T) | Not run on this backend | 18.373 | — | 0.174 |
| NumPy (6× bincount) | — | 33.739 | — | 0.039 |
| Numba (1T) | — | 15.459 | — | 0.178 |
| Numba (parallel) | — | 10.702 | — | 1.429 |
| PyTorch (scatter) | — | 16.916 | — | 0.020 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.341 | 2.409 | 0.647 | 0.271 |
| Parakeet (par.parfor) | 0.306 | 1.791 | 0.404 | 0.203 |
| Parakeet (NumPy) | 0.576 | 5.946 | 1.269 | 0.818 |
| Parakeet (Biotite atoms to result) | 2.675 | Not run on this backend | 6.254 | — |
| PyTorch (torch.compile) | 0.096 | — | 1.847 | — |
| JAX (jit) | 0.259 | — | 0.472 | — |
| Parakeet (loop, 1T) | Not run on this backend | 8.268 | — | 0.189 |
| NumPy (broadcast) | — | 38.071 | — | 0.043 |
| Biotite (dihedral) | — | 35.186 | — | 0.034 |
| Numba (parallel) | — | 1.268 | — | 0.605 |
| PyTorch (vectorized) | — | 15.172 | — | 0.029 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.257 | — | 4.168 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.627 | Not run on this backend | 0.459 | — |
| Parakeet (filter_pairs) | 2.163 | Not run on this backend | 0.374 | — |
| Parakeet (Biotite atoms to result) | 4.371 | 3.914 | 0.474 | 0.227 |
| PyTorch (cdist + nonzero) | 1.038 | — | 0.043 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.685 | — | 0.534 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.302 | — | 0.207 |
| Parakeet (par.filter_pairs) | Not run on this backend | 4.091 | — | 0.193 |
| Parakeet (loop, 1T) | Not run on this backend | 12.662 | — | 0.186 |
| SciPy (cKDTree.query_pairs) | — | 4.258 | — | 0.004 |
| Biotite (CellList) | — | 6.391 | — | 0.010 |
| Numba (parallel O(N^2)) | — | 3.300 | — | 0.963 |
| SciPy (cdist full matrix) | — | 86.245 | — | 0.085 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 129.155 | 62.133 | 0.789 | 0.389 |
| Parakeet (FASTQ text pairs to result) | 205.938 | 97.787 | 0.818 | 0.442 |
| Parakeet (read comprehension) | Not run on this backend | 70.149 | — | 0.454 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 235.661 | — | 0.494 |
| Numba (parallel rolling) | — | 454.510 | — | 2.500 |
| Biotite (KmerAlphabet) | — | 3,265.612 | — | 3.302 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.714 | Not run on this backend | 0.923 | — |
| Parakeet (list[str] to result) | 9.179 | 3.489 | 0.291 | 0.140 |
| Parakeet (packed, multicore) | Not run on this backend | 1.832 | — | 0.628 |
| Parakeet (packed, 1T) | Not run on this backend | 7.458 | — | 0.343 |
| Numba (same unitig scoring, parallel) | — | 1.275 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.264 | Not run on this backend | 0.961 | — |
| Parakeet (list[str] to abundance) | 62.340 | 38.124 | 1.007 | 0.575 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.307 | — | 0.506 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 98.491 | — | 0.475 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 84.162 | — | 0.479 |
| Numba (parallel EC + EM) | — | 25.959 | — | 3.111 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 22.244 | 3.155 | 2.205 | 0.709 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.924 | — | 1.127 |
| Parakeet (1T) | Not run on this backend | 19.769 | — | 0.021 |
| Numba (parallel, 32T) | — | 4.852 | — | 7.920 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,205.442 | — | 1.211 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.766 | 1.641 | 0.768 | 0.414 |
| Parakeet (pandas, dense keys) | 3.602 | 3.403 | 0.618 | 0.633 |
| Parakeet (SeriesGroupBy .agg) | 2.933 | 3.393 | 0.443 | 0.436 |
| Parakeet (pandas, dynamic keys) | 18.750 | 22.186 | 0.978 | 0.584 |
| Parakeet (direct pd.DataFrame) | 19.564 | 25.206 | 0.720 | 0.577 |
| pandas (eager) | — | 17.095 | — | 0.020 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 56.542 | 30.507 | 0.963 | 0.486 |
| Parakeet (direct pd.DataFrame) | 58.916 | 48.149 | 0.779 | 0.521 |
| pandas (eager) | — | 30.816 | — | 0.023 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.071 | 11.548 | 0.807 | 0.656 |
| Parakeet (direct pd.DataFrame) | 14.755 | 16.416 | 0.646 | 0.466 |
| pandas (eager) | — | 7.300 | — | 0.010 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.498 | 3.275 | 0.331 | 0.228 |
| Parakeet (direct pd.DataFrame) | 5.529 | 6.093 | 0.230 | 0.189 |
| pandas (eager) | — | 4.418 | — | 0.005 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.902 | 2.032 | 0.364 | 0.353 |
| Parakeet (direct pd.Series) | 10.820 | 3.265 | 0.259 | 0.217 |
| pandas (eager) | — | 17.774 | — | 0.026 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 16.878 | 4.774 | 0.635 | 0.354 |
| Parakeet (direct pd.Series) | 20.190 | 6.242 | 0.454 | 0.261 |
| pandas (eager) | — | 20.406 | — | 0.021 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.402 | 1.672 | 0.355 | 0.291 |
| Parakeet (direct pd.Series Arrow) | 2.648 | 1.944 | 0.240 | 0.199 |
| pandas (eager, object str) | — | 14.042 | — | 0.017 |
| pandas (eager, pyarrow str) | — | 14.280 | — | 0.018 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.447 | 7.895 | 0.463 | 0.397 |
| Parakeet (direct pd.Series Float64) | 10.531 | 8.489 | 0.358 | 0.265 |
| pandas (eager) | — | 20.338 | — | 0.022 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.139 | 5.199 | 0.317 | 0.254 |
| Parakeet (direct pd.DataFrame) | 5.684 | 7.012 | 0.249 | 0.237 |
| pandas (eager) | — | 17.618 | — | 0.021 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.948 | 0.411 | 0.241 | 0.150 |
| Python class + NumPy (eager) | — | 2.442 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.121 | 3.697 | 0.212 | 0.128 |
| Parakeet (Alphabet LUT) | 2.411 | 1.037 | 0.210 | 0.128 |
| Parakeet (loop) | 1.906 | Not run on this backend | 0.213 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.470 | — | 0.142 |
| NumPy (broadcast) | — | 8.928 | — | 0.010 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.831 | 1.749 | 1.371 | 0.724 |
| pandas (eager) | — | 0.220 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.314 | 1.068 | 0.293 | 0.166 |
| pandas (eager) | — | 0.942 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 5.186 | 4.016 | 0.319 | 0.199 |
| pandas (eager) | — | 5.549 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.801 | 1.623 | 0.343 | 0.256 |
| pandas (eager) | — | 2.463 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.746 | 0.468 |
| Parakeet (comprehension) | 0.837 | 0.375 |
| Parakeet (par.* combinators) | 0.590 | 0.370 |
| Parakeet (par.map) | 0.751 | 0.352 |
| Parakeet (for loop) | 0.759 | 0.365 |
| Numba (parallel) | 0.385 | 1.132 |
| Faiss (IndexFlatL2) | 0.454 | 0.003 |
| SciPy (cKDTree) | 8.451 | 0.010 |
| scikit-learn (brute) | 1.136 | 0.019 |
| PyKeOps | 0.646 | 6.333 |
| PyTorch (cdist) | 176.958 | 0.257 |
| NumPy | 8.876 | 0.019 |
| JAX jit (blocked GEMM) | 0.712 | 0.479 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.810 | 0.513 |
| Parakeet (par.nn helpers) | 1.841 | 0.404 |
| Parakeet (comprehension) | 1.270 | 0.278 |
| Parakeet (par.* combinators) | 1.751 | 0.382 |
| Parakeet (for loop) | 2.601 | 0.294 |
| Numba (parallel) | 0.662 | 1.622 |
| PyKeOps | 0.993 | 6.175 |
| SciPy (cdist) | 2.027 | 0.007 |
| PyTorch (cdist) | 196.298 | 0.199 |
| NumPy | 10.391 | 0.011 |
| JAX jit (blocked GEMM) | 1.389 | 0.108 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.858 | 0.003 |
| Parakeet (comprehension) | 1.754 | 0.002 |
| Parakeet (par.* combinators) | 1.700 | 0.002 |
| Parakeet (par.map) | 1.977 | 0.002 |
| Parakeet (for loop) | 1.967 | 0.002 |
| Numba (parallel) | 4.152 | 0.004 |
| Faiss (IndexFlatL2) | 2.614 | 0.003 |
| SciPy (cKDTree) | 14.165 | 0.018 |
| scikit-learn (brute) | 18.164 | 0.018 |
| PyKeOps | 3.315 | 6.081 |
| PyTorch (cdist) | 235.097 | 0.240 |
| NumPy | 300.256 | 0.332 |
| JAX jit (blocked GEMM) | 7.624 | 0.117 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 42.136 | 0.031 |
| Parakeet (par.nn helpers) | 37.219 | 0.042 |
| Parakeet (comprehension) | 4.961 | 0.005 |
| Parakeet (par.* combinators) | 43.814 | 0.035 |
| Parakeet (for loop) | 11.691 | 0.011 |
| Numba (parallel) | 5.594 | 0.006 |
| PyKeOps | 5.440 | 6.347 |
| SciPy (cdist) | 90.851 | 0.084 |
| PyTorch (cdist) | 235.432 | 0.240 |
| NumPy | 340.322 | 0.320 |
| JAX jit (blocked GEMM) | 17.756 | 0.135 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.553 | 0.306 |
| Parakeet (par.nn helpers) | 2.459 | 0.319 |
| Parakeet (par.* combinators) | 7.705 | 0.426 |
| PyTorch SDPA | 599.276 | 0.831 |
| NumPy | 8.171 | 0.022 |
| JAX jit (causal SDPA) | 3.856 | 0.120 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.486 | 0.313 |
| Parakeet (par.nn helpers) | 1.681 | 0.307 |
| Parakeet (par.* combinators) | 1.671 | 0.353 |
| PyTorch (cross_entropy) | 2.480 | 0.004 |
| NumPy | 4.468 | 0.005 |
| JAX jit (blocked logsumexp) | 4.503 | 0.167 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 1.272 | 0.293 |
| Parakeet (comprehension) | 1.000 | 0.293 |
| Parakeet (NumPy broadcast) | 0.977 | 0.295 |
| Parakeet (for loop) | 0.926 | 0.295 |
| Numba (parallel) | 0.894 | 2.349 |
| Numba (serial) | 0.264 | 0.402 |
| PyTorch (scatter_add) | 0.431 | 0.001 |
| NumPy | 0.673 | 0.001 |
| JAX jit (segment sum) | 0.979 | 0.115 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.40.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`7a52664acf1c`](https://github.com/iskandr/parakeet/commit/7a52664acf1cd24e210d40aff5287d0a2fb19bc1).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.1 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |



### Backend failure & cross-backend parity audit

Parakeet and comparator arm failures (excluding expected baseline OOMs): **0**.

Cross-backend Parakeet coverage gaps (**124** arm(s) succeeded on one backend and failed or did not run on another):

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
| `nanogpt` | `large_B32_T256_C384_L6` | parakeet_nn_module_fp32 | 32-core CPU | A100 | not run / missing on this backend |
| `nanogpt` | `large_B32_T256_C384_L6` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_nn_module_fp32 | 32-core CPU | A100 | not run / missing on this backend |
| `nanogpt` | `med_B32_T128_C256_L4` | parakeet_nn_module_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `small_B16_T64_C128_L2` | parakeet_batched_tf32 | A100 | 32-core CPU | not run / missing on this backend |
| `nanogpt` | `small_B16_T64_C128_L2` | parakeet_nn_module_fp32 | 32-core CPU | A100 | not run / missing on this backend |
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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.40.0/benchmarks)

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
| Parakeet (planned) | 0.268 | 0.761 | 0.829 | 0.487 |
| Parakeet (source order) | 1.245 | 4.912 | 1.103 | 0.203 |
| JAX jit (factored) | 0.254 | 1.149 | 0.223 | 0.156 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.234 | 0.664 | 0.540 | 0.193 |
| Parakeet (source order) | 0.954 | 0.686 | 0.442 | 0.168 |
| JAX jit (factored) | 0.183 | 0.198 | 0.170 | 0.083 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.188 | 0.775 | 0.547 | 0.207 |
| Parakeet (source order) | 1.071 | 1.033 | 0.510 | 0.189 |
| JAX jit (factored) | 0.219 | 0.538 | 0.136 | 0.071 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.364 | 1.153 | 0.722 | 0.177 |
| Parakeet (separate projections) | 0.333 | 0.895 | 0.696 | 0.013 |
| JAX jit (factored) | 0.378 | 3.989 | 5.070 | 0.074 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.277 | 2.824 | 0.618 | 0.248 |
| StableHLO (JAX PJRT) | 0.346 | 0.626 | 1.159 | 0.066 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.201 | Not run on this backend | 0.243 | — |
| Parakeet (NVRTC) | 0.192 | Not run on this backend | 0.092 | — |
| JAX jit | 0.256 | 0.922 | 0.088 | 0.017 |
| Parakeet (CPU) | Not run on this backend | 0.226 | — | 0.237 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.438 | 3.097 | 0.814 | 0.607 |
| JAX jit (sorted segment reductions) | 0.612 | 5.620 | 0.394 | 0.412 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.941 | 2.349 | 0.405 | 0.261 |
| JAX jit (rolling hyperplane JVP) | 3.354 | 6.898 | 0.202 | 0.296 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.629 | 1.313 | 0.480 | 0.404 |
| JAX jit (rolling hyperplanes) | 3.653 | 3.692 | 0.221 | 0.316 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.556 | 2.025 | 0.404 | 0.433 |
| Parakeet (Arrow input) | 4.943 | 8.930 | 0.275 | 0.209 |
| pandas Categorical | — | 0.091 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.245 | 2.389 | 0.231 | 0.177 |
| JAX jit (static dictionary) | 0.220 | 0.282 | 0.091 | 0.093 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.331 | 1.388 | 0.324 | 0.465 |
| JAX jit (packed gather) | 0.182 | 0.803 | 0.112 | 0.116 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

In v1.40.0 the A100 module comparison checked every parameter gradient with zero host uploads and zero host downloads. An earlier candidate copied a split reduction and its scalar cotangent through host memory. Both now stay on the device. The measured launch count increased from 125 to 127.

<!-- measurements torch_interop -->

### float16 dense product (512 × 384 × 256)

![float16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.531 | 1.597 | 1.177 | 0.263 |
| PyTorch matmul | 0.038 | 71.816 | 0.203 | 0.071 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.537 | 3.150 | 0.933 | 0.523 |
| PyTorch matmul | 0.063 | 6.900 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.505 | 1.352 | 0.820 | 0.240 |
| PyTorch matmul | 0.031 | 73.194 | 0.163 | 0.072 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.511 | 1.529 | 0.664 | 0.411 |
| PyTorch matmul | 0.064 | 8.162 | 0.001 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.726 | 14.050 | 0.003 | 0.466 |
| PyTorch eager | 0.436 | 3.299 | 0.001 | 0.009 |
| torch.compile | 0.439 | 3.369 | 1.508 | 1.994 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.926 | 177.798 | 10.268 | 6.336 |
| PyTorch eager | 5.662 | 99.020 | 0.007 | 0.131 |
| torch.compile | 2.259 | 78.946 | 9.864 | 6.614 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.602 | 2.830 | 2.423 | 0.520 |
| PyTorch eager | 0.064 | 1.698 | 0.147 | 0.022 |
| torch.compile | 0.115 | 1.816 | 5.426 | 17.391 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.651 | 2.287 | 2.710 | 0.801 |
| xarray with CuPy | 0.598 | — | 0.364 | — |
| xarray with NumPy | — | 3.523 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.091 | 2.726 | 0.698 | 1.663 |
| xarray with CuPy | 0.809 | — | 0.132 | — |
| xarray with NumPy | — | 9.084 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.432 | 2.606 | 0.495 | 0.326 |
| CuPy sparse | 0.607 | — | 9.596 | — |
| SciPy sparse | — | 6.940 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.760 | 2.440 | 0.496 | 0.331 |
| CuPy | 1.771 | — | 6.787 | — |
| Parakeet (Arrow batch to result) | 2.417 | 3.338 | 0.003 | 0.003 |
| NumPy | — | 0.479 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 9.125 | 21.940 | 3.252 | 0.756 |
| CuPy | 0.988 | — | 1.304 | — |
| NumPy | — | 4.948 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.096 | 1.104 | 1.573 | 0.877 |
| CuPy | 0.928 | — | 1.941 | — |
| NumPy | — | 7.605 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.594 | 1.466 | 1.052 | 0.572 |
| CuPy | 0.525 | — | 1.171 | — |
| NumPy | — | 0.702 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.405 | 1.097 | 1.371 | 0.445 |
| CuPy | 0.329 | — | 0.307 | — |
| NumPy | — | 0.458 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.607 | 2.311 | 0.920 | 0.661 |
| CuPy | 0.902 | — | 0.100 | — |
| NumPy | — | 1.274 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.365 | 0.843 | 0.335 | 0.255 |
| CuPy | 0.122 | — | 0.371 | — |
| NumPy | — | 0.341 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.345 | 0.242 | 0.239 | 0.187 |
| RDKit bulk (CPU) | 0.029 | 0.023 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 10.365 | 8.673 | 0.011 | 0.009 |
| RDKit parse and bulk (CPU) | 5.962 | 5.284 | 0.006 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.40.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.392 | 1.275 | 0.474 | 0.522 |
| JAX ragged_dot | 0.337 | 5.657 | 3.276 | 0.174 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.314 | 0.965 | 0.254 | 0.220 |
| CuPy | 0.458 | — | 0.727 | — |
| NumPy | — | 1.579 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.319 | 0.601 | 0.242 | 0.181 |
| CuPy | 0.273 | — | 0.200 | — |
| NumPy | — | 0.939 | — | 0.001 |

<!-- end measurements -->
