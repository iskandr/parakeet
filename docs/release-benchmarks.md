# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.38 was measured on a physical NVIDIA A100 and a 32-core CPU allocation as recorded in the [hardware report](#hardware-methodology-and-raw-data). The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/tree/v1.53.38) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.238 | 428.740 | 1.352 | 1.020 |
| Parakeet (comprehension) | 31.248 | 426.721 | 0.365 | 0.736 |
| Parakeet (par.* combinators) | 31.234 | 435.498 | 0.997 | 0.731 |
| Parakeet (par.map) | 31.271 | 429.391 | 0.597 | 0.747 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 47.231 | — | 0.204 | — |
| torch.compile | 18.804 | — | 8.798 | — |
| torch.compile (broadcast) | 75.232 | — | 6.862 | — |
| JAX jit | 130.180 | — | 0.502 | — |
| JAX jit (blocked GEMM) | 26.193 | 500.685 | 2.689 | 0.582 |
| Faiss (IndexFlatL2) | 19.063 | 200.169 | 0.084 | 0.417 |
| PyKeOps | 43.016 | 1,308.464 | 0.188 | 5.173 |
| Numba (parallel) | — | 1,900.054 | — | 3.251 |
| SciPy (cKDTree) | — | 3,662.884 | — | 3.932 |
| scikit-learn (brute) | — | 4,469.050 | — | 4.712 |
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
| Parakeet (NumPy style) · untiled | 7.922 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.747 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.931 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.925 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.504 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.909 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.590 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.994 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.959 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.149 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.814 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.049 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 66.435 | 844.570 | 2.754 | 1.667 |
| Parakeet (par.nn helpers) | 66.369 | 844.482 | 0.663 | 1.472 |
| Parakeet (comprehension) | 66.533 | 844.025 | 1.422 | 1.572 |
| Parakeet (par.* combinators) | 66.417 | 833.573 | 0.575 | 1.530 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 103.981 | — | 0.111 | — |
| torch.compile | 40.365 | — | 4.682 | — |
| torch.compile (broadcast) | 96.928 | — | 3.976 | — |
| JAX jit | 155.231 | — | 10.034 | — |
| JAX jit (blocked GEMM) | 55.708 | 2,946.374 | 2.208 | 3.019 |
| PyKeOps | 46.843 | 2,520.799 | 0.161 | 6.305 |
| Numba (parallel) | — | 2,814.617 | — | 3.934 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 17.233 | 402.438 | 4.680 | 1.022 |
| Parakeet (par.nn helpers) | 17.215 | 405.186 | 0.466 | 1.017 |
| Parakeet (par.* combinators) | 17.547 | 402.323 | 4.708 | 1.162 |
| CuPy | 129.001 | — | 5.713 | — |
| PyTorch SDPA | 12.690 | 28,527.482 | 0.021 | 31.163 |
| torch.compile | 12.826 | — | 0.145 | — |
| JAX jit | 26.413 | — | 4.539 | — |
| JAX jit (causal SDPA) | 26.523 | 3,004.755 | 0.695 | 2.563 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.420 | 7.241 | 0.544 | 0.261 |
| Parakeet (comprehension) | 13.422 | 7.205 | 0.367 | 0.245 |
| Parakeet (NumPy broadcast) | 13.420 | 7.443 | 0.327 | 0.251 |
| Parakeet (for loop) | 13.455 | 7.441 | 0.372 | 0.248 |
| CuPy | 26.416 | — | 1.064 | — |
| PyTorch (scatter_add) | 26.427 | 87.223 | 0.082 | 0.087 |
| torch.compile | 13.337 | — | 0.901 | — |
| JAX jit | 16.735 | — | 0.200 | — |
| JAX jit (segment sum) | 16.571 | 97.755 | 0.172 | 0.148 |
| Numba (parallel) | — | 7.269 | — | 1.309 |
| Numba (serial) | — | 53.438 | — | 0.548 |
| NumPy | — | 145.623 | — | 0.146 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 112.716 | Not run on this backend | 1.894 | — |
| Parakeet (BFS->DFS, CUDA) | 113.120 | Not run on this backend | 1.857 | — |
| XGBoost (CUDA hist, 1 tree) | 7.450 | — | 0.064 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 12.908 | — | 0.733 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.853 | — | 0.927 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 13.465 | — | 0.809 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 7.549 | — | 1.121 |
| scikit-learn (HistGB) | — | 163.094 | — | 0.196 |
| LightGBM (1 tree) | — | 3.292 | — | 0.701 |
| XGBoost (hist, 1 tree) | — | 2.193 | — | 0.340 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 65.618 | Not run on this backend | 0.067 | — |
| Parakeet (BFS->DFS, CUDA) | 65.587 | Not run on this backend | 0.067 | — |
| XGBoost (CUDA hist, 1 tree) | 7.926 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 6.209 | — | 0.007 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 3.445 | — | 0.004 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 6.165 | — | 0.007 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 3.531 | — | 0.004 |
| scikit-learn (HistGB) | — | 159.896 | — | 0.161 |
| LightGBM (1 tree) | — | 4.773 | — | 0.018 |
| XGBoost (hist, 1 tree) | — | 1.960 | — | 0.007 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.785 | 744.495 | 2.865 | 1.148 |
| Parakeet (par.nn helpers) | 38.802 | 744.024 | 0.275 | 1.144 |
| Parakeet (par.* combinators) | 38.962 | 746.993 | 0.726 | 1.261 |
| CuPy | 76.646 | — | 0.720 | — |
| PyTorch (cross_entropy) | 21.795 | 792.705 | 0.025 | 0.885 |
| torch.compile | 12.728 | — | 2.191 | — |
| JAX jit | 16.999 | — | 5.793 | — |
| JAX jit (blocked logsumexp) | 25.225 | 931.489 | 1.778 | 1.282 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.259 | 15.366 | 0.474 | 0.125 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.263 | 21.065 | 9.890 | 6.887 | 7.2e-08 | 5.9e-08 | 107 |
| Parakeet par.nn.Module FP32 | 2.652 | 22.147 | 6.994 | 7.094 | 5.8e-08 | 6.7e-08 | 111 |
| Parakeet NumPy functional TF32 | 1.945 | Not run on this backend | 10.652 | — | 7.6e-05 | — | 106 |
| Parakeet par.nn.Module TF32 | 2.404 | Not run on this backend | 7.639 | — | 7.7e-05 | — | 110 |
| torch.compile FP32 | 4.612 | 10.597 | 16.740 | 18.319 | 4.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.773 | — | 10.907 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.696 | — | 10.501 | — | 7.3e-05 | — | — |
| JAX jit FP32 | 2.276 | 13.223 | 62.903 | 0.576 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 1.828 | — | 19.950 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.245 | 66.600 | 0.036 | 0.099 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.449 | 106.460 | 9.752 | 10.400 | 1.5e-07 | 1.8e-07 | 174 |
| Parakeet par.nn.Module FP32 | 11.793 | 106.602 | 7.867 | 10.712 | 1.4e-07 | 1.8e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.914 | Not run on this backend | 8.402 | — | 7.8e-05 | — | 178 |
| Parakeet par.nn.Module TF32 | 6.453 | Not run on this backend | 5.903 | — | 7.8e-05 | — | 187 |
| torch.compile FP32 | 9.078 | 49.759 | 13.480 | 8.327 | 1.8e-07 | 1.2e-07 | — |
| torch.compile TF32 | 8.708 | — | 12.046 | — | 7.6e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 8.858 | — | 9.352 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 13.033 | 136.806 | 88.918 | 1.162 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 7.124 | — | 27.893 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 55.347 | 394.569 | 0.071 | 0.542 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 49.767 | 424.125 | 10.504 | 13.945 | 1.9e-07 | 1.4e-07 | 230 |
| Parakeet par.nn.Module FP32 | 50.540 | 423.819 | 9.519 | 15.394 | 1.8e-07 | 1.4e-07 | 242 |
| Parakeet NumPy functional TF32 | 16.684 | Not run on this backend | 5.991 | — | 8.2e-05 (4 outlier leaves) | — | 237 |
| Parakeet par.nn.Module TF32 | 17.263 | Not run on this backend | 5.862 | — | 8.2e-05 (6 outlier leaves) | — | 251 |
| torch.compile FP32 | 46.221 | 242.634 | 17.707 | 11.329 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 16.586 | — | 14.771 | — | 8.2e-05 (4 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.145 | — | 12.819 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 47.281 | 570.541 | 88.971 | 1.522 | 1.8e-07 | 1.6e-07 | — |
| JAX jit TF32 | 22.242 | — | 30.555 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.38/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 16.828 | 0.490 |
| Parakeet TF32 PTX | 5.691 | 22.237 |
| Parakeet TF32 NVRTC | 5.869 | 14.688 |
| Parakeet TF32 nvcc | 6.118 | 20.450 |
| torch.compile FP32 | 8.846 | 15.298 |
| torch.compile TF32 | 7.697 | 11.118 |
| torch.compile SDPA TF32 | 8.114 | 9.693 |
| JAX jit FP32 | 12.349 | 83.547 |
| JAX jit TF32 | 6.128 | 26.639 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 16.936 | 1,563.166 | 0.672 | 2.332 |
| Parakeet (2D comprehension) | 15.778 | 1,470.115 | 0.438 | 1.691 |
| PyTorch (CUDA eager) | 377.297 | — | 0.425 | — |
| PyTorch (CUDA torch.compile) | 17.690 | — | 201.320 | — |
| JAX (CUDA jit) | 48.095 | — | 8.620 | — |
| Numba (parallel) | — | 1,242.569 | — | 2.078 |
| PyTorch (shifted stencil) | — | 16,256.291 | — | 15.376 |
| JAX (jit shifted stencil) | — | 3,984.894 | — | 3.766 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 14.245 | 507.187 | 2.847 | 1.377 |
| Parakeet (online parfor, O(N) mem) | 847.449 | 771.063 | 1.449 | 1.573 |
| PyTorch (CUDA eager) | 54.813 | — | 0.314 | — |
| PyTorch (CUDA torch.compile) | 17.280 | — | 28.105 | — |
| JAX (CUDA jit) | 14.395 | — | 5.601 | — |
| SciPy (cdist + logsumexp) | — | 25,647.454 | — | 25.520 |
| Numba (parallel online) | — | 1,199.600 | — | 2.510 |
| PyTorch (cdist + logsumexp) | — | 2,075.996 | — | 2.070 |
| JAX (jit + logsumexp) | — | 343.510 | — | 0.414 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.817 | 126.897 | 0.320 | 0.304 |
| Parakeet (NumPy vectorized) | 9.970 | 130.066 | 1.062 | 0.421 |
| PyTorch (CUDA eager) | 1,032.352 | — | 1.033 | — |
| JAX (CUDA jit) | 41.394 | — | 0.207 | — |
| NumPy (vectorized RK4) | — | 71,672.839 | — | 71.069 |
| Numba (parallel) | — | 735.207 | — | 1.176 |
| PyTorch (vectorized RK4) | — | 7,545.897 | — | 7.485 |
| JAX (jit + fori_loop) | — | 7,909.022 | — | 7.959 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 804.136 | 206.591 | 1.698 | 0.549 |
| Parakeet (par.value_and_grad) | 81.096 | 207.472 | 0.824 | 0.734 |
| Parakeet (closed-form grad) | 81.464 | 209.750 | 0.646 | 0.600 |
| PyTorch (CUDA autograd) | 42.303 | — | 0.111 | — |
| JAX (CUDA jit + value_and_grad) | 37.618 | — | 0.515 | — |
| NumPy (vectorized GD) | — | 589.334 | — | 0.586 |
| Numba (parallel) | — | 219.546 | — | 1.225 |
| PyTorch (autograd GD) | — | 402.569 | — | 0.406 |
| JAX (jit + value_and_grad) | — | 1,927.653 | — | 2.009 |
| scikit-learn (L-BFGS solver) | — | 246.755 | — | 0.246 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.590 | 8.024 | 0.365 | 0.439 |
| JAX (sorted segment sum) | 6.619 | — | 0.216 | — |
| Parakeet (comprehension) | Not run on this backend | 8.468 | — | 0.217 |
| Parakeet (loop, 1T) | Not run on this backend | 8.105 | — | 0.229 |
| SciPy (scipy.sparse CSR) | — | 55.069 | — | 0.059 |
| Numba (parallel) | — | 6.613 | — | 1.606 |
| PyTorch (sparse CSR mm) | — | 9.924 | — | 0.013 |
| JAX (jit segment_sum) | — | 135.848 | — | 0.247 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.796 | 1.923 | 0.608 | 0.186 |
| JAX (batched anti-diagonals) | 4.835 | — | 0.159 | — |
| Parakeet (loop, 1T) | Not run on this backend | 53.588 | — | 0.229 |
| Numba (parallel) | — | 1.841 | — | 0.698 |
| NumPy (anti-diagonal batched) | — | 541.721 | — | 0.547 |
| PyTorch (anti-diagonal batched) | — | 123.476 | — | 0.122 |
| JAX (vmap + lax.scan) | — | 88.707 | — | 0.342 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.214 | 0.655 | 0.773 | 0.246 |
| JAX (jit + lax.scan) | 3.716 | 40.219 | 0.171 | 0.181 |
| NumPy (batched vectorized) | — | 463.361 | — | 0.480 |
| Numba (parallel) | — | 1.574 | — | 1.021 |
| PyTorch (batched vectorized) | — | 40.329 | — | 0.037 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.192 | 6.323 | 0.495 | 2.014 |
| Parakeet (par.map) | 0.180 | Not run on this backend | 0.274 | — |
| Parakeet (comprehension) | 0.185 | 3.301 | 0.269 | 0.131 |
| PyTorch (torch.compile) | 0.183 | — | 4.130 | — |
| PyTorch (eager) | 0.759 | — | 0.054 | — |
| JAX (jit) | 0.280 | — | 0.201 | — |
| Parakeet (par operators) | Not run on this backend | 3.302 | — | 0.132 |
| Parakeet (loop, 1T) | Not run on this backend | 3.365 | — | 0.131 |
| NumPy (broadcast) | — | 117.158 | — | 0.144 |
| Numba (parallel) | — | 6.979 | — | 1.612 |
| Numba (1T) | — | 85.413 | — | 0.295 |
| PyTorch (CPU) | — | 374.512 | — | 0.349 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.186 | Not run on this backend | 0.243 | — |
| Parakeet (comprehension) | 0.182 | 3.610 | 0.279 | 0.125 |
| JAX (jit) | 4.482 | — | 0.106 | — |
| Parakeet (par operators) | Not run on this backend | 3.603 | — | 0.127 |
| Parakeet (loop, 1T) | Not run on this backend | 105.939 | — | 0.203 |
| NumPy (vectorized) | — | 1,261.853 | — | 1.234 |
| Numba (parallel) | — | 7.571 | — | 0.480 |
| Numba (1T) | — | 101.351 | — | 0.268 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.269 | Not run on this backend | 0.511 | — |
| Parakeet (NumPy) | 0.264 | 0.802 | 0.451 | 0.171 |
| Parakeet (comprehension) | 0.267 | 0.822 | 0.565 | 0.172 |
| PyTorch (torch.compile) | 0.577 | — | 1.197 | — |
| JAX (jit) | 0.451 | — | 2.154 | — |
| Parakeet (par operators) | Not run on this backend | 0.422 | — | 0.275 |
| Parakeet (loop, 1T) | Not run on this backend | 19.422 | — | 0.233 |
| NumPy (broadcast) | — | 843.750 | — | 0.850 |
| Numba (parallel) | — | 1.999 | — | 0.423 |
| PyTorch (broadcast) | — | 159.192 | — | 0.156 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.407 | 3.492 | 0.404 | 0.302 |
| Parakeet (par.parfor) | 0.377 | Not run on this backend | 0.361 | — |
| Parakeet (comprehension) | 0.382 | 3.456 | 0.371 | 0.282 |
| PyTorch (torch.compile) | 0.387 | — | 3.846 | — |
| JAX (jit) | 2.162 | — | 0.078 | — |
| Parakeet (par operators) | Not run on this backend | 3.494 | — | 0.250 |
| Parakeet (loop, 1T) | Not run on this backend | 6.021 | — | 0.467 |
| NumPy (slicing) | — | 34.060 | — | 0.035 |
| Numba (parallel) | — | 1.543 | — | 0.566 |
| PyTorch (conv2d) | — | 190.132 | — | 0.196 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 0.659 | Not run on this backend | 0.364 | — |
| JAX (associative_scan) | 1.128 | — | 1.066 | — |
| Parakeet (parallel scan) | Not run on this backend | 1.532 | — | 0.421 |
| Parakeet (SciPy lfilter) | Not run on this backend | 1.621 | — | 0.421 |
| Parakeet (1T) | Not run on this backend | 27.694 | — | 0.286 |
| SciPy (lfilter) | — | 110.827 | — | 0.112 |
| Numba (1T) | — | 37.263 | — | 0.152 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.614 | 12.052 | 1.132 | 0.459 |
| Parakeet (comprehension) | 1.660 | 12.152 | 0.919 | 0.460 |
| PyTorch (torch.compile) | 0.782 | — | 2.130 | — |
| JAX (jit) | 0.941 | — | 0.449 | — |
| Parakeet (loop, 1T) | Not run on this backend | 83.124 | — | 0.332 |
| NumPy (matmul + add.at) | — | 134.291 | — | 0.141 |
| Numba (parallel) | — | 10.355 | — | 2.258 |
| PyTorch (cdist + scatter) | — | 126.055 | — | 0.126 |
| scikit-learn (KMeans, 1 iter) | — | 30.346 | — | 0.050 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.38/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.803 | Not run on this backend | 0.548 | — |
| Parakeet (Biotite sequences to score) | 12.259 | 2.377 | 0.745 | 0.380 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.466 | — | 0.272 |
| Parakeet (traceback, multicore) | Not run on this backend | 0.960 | — | 0.709 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.133 | — | 0.572 |
| Biopython (C PairwiseAligner) | — | 13.195 | — | 0.014 |
| Biotite (Cython align_optimal) | — | 22.409 | — | 0.023 |
| parasail (C SIMD) | — | 9.883 | — | 0.010 |
| Numba (parallel) | — | 0.336 | — | 1.145 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.566 | Not run on this backend | 0.703 | — |
| Parakeet (list[str] to result) | 2.258 | 0.766 | 0.664 | 0.226 |
| Parakeet (pandas Arrow strings to result) | 2.247 | 0.720 | 0.390 | 0.219 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.312 | — | 0.445 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.005 | — | 0.172 |
| Parakeet (naive DP, multicore) | Not run on this backend | 2.756 | — | 0.163 |
| edlib (C++ Myers) | — | 6.283 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.770 | — | 0.005 |
| Numba (parallel) | — | 0.138 | — | 1.771 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.210 | Not run on this backend | 1.141 | — |
| PyTorch (torch.compile float32) | 0.866 | — | 3.289 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 1.344 | — | 0.912 |
| Parakeet (tiled, 1T) | Not run on this backend | 32.844 | — | 0.315 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.462 | — | 0.172 |
| RDKit (C++ BulkTanimoto) | — | 286.029 | — | 0.286 |
| Numba (parallel) | — | 1.392 | — | 0.685 |
| SciPy (cdist jaccard) | — | 7,775.263 | — | 7.789 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.587 | Not run on this backend | 5.886 | — |
| Parakeet (comprehension) | 0.647 | Not run on this backend | 5.607 | — |
| Parakeet (Biotite atoms to result) | 2.361 | Not run on this backend | 5.597 | — |
| PyTorch (batched SVD) | 2.084 | 6.541 | 0.933 | 0.062 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.422 | — | 2.666 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.465 | — | 2.364 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.941 | — | 1.657 |
| NumPy (batched SVD) | — | 24.447 | — | 0.027 |
| Biotite (batched f32) | — | 22.742 | — | 0.025 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.205 | — | 2.474 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.458 | Not run on this backend | 0.311 | — |
| PyTorch (scatter_add) | 0.958 | — | 0.026 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 4.409 | — | 0.211 |
| Parakeet (scatter, 1T) | Not run on this backend | 37.920 | — | 0.173 |
| Parakeet (naive loop, 1T) | Not run on this backend | 25.006 | — | 0.158 |
| NumPy (6× bincount) | — | 46.109 | — | 0.052 |
| Numba (1T) | — | 20.078 | — | 0.409 |
| Numba (parallel) | — | 12.612 | — | 1.745 |
| PyTorch (scatter) | — | 19.084 | — | 0.017 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.132 | 1.072 | 0.538 | 0.267 |
| Parakeet (par.parfor) | 0.135 | 0.788 | 0.775 | 0.208 |
| Parakeet (NumPy) | 0.310 | 1.653 | 1.726 | 0.845 |
| Parakeet (Biotite atoms to result) | 2.867 | Not run on this backend | 2.348 | — |
| PyTorch (torch.compile) | 0.156 | — | 2.062 | — |
| JAX (jit) | 0.251 | — | 0.439 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.194 | — | 0.205 |
| NumPy (broadcast) | — | 36.134 | — | 0.047 |
| Biotite (dihedral) | — | 37.506 | — | 0.038 |
| Numba (parallel) | — | 0.359 | — | 0.806 |
| PyTorch (vectorized) | — | 7.332 | — | 0.009 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 2.154 | — | 1.374 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 1.950 | Not run on this backend | 0.596 | — |
| Parakeet (filter_pairs) | 1.916 | Not run on this backend | 0.634 | — |
| Parakeet (Biotite atoms to result) | 4.384 | 2.188 | 0.524 | 0.267 |
| PyTorch (cdist + nonzero) | 1.068 | — | 0.047 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 0.774 | — | 0.761 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.018 | — | 0.223 |
| Parakeet (par.filter_pairs) | Not run on this backend | 1.830 | — | 0.205 |
| Parakeet (loop, 1T) | Not run on this backend | 18.317 | — | 0.205 |
| SciPy (cKDTree.query_pairs) | — | 5.354 | — | 0.006 |
| Biotite (CellList) | — | 6.588 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.236 | — | 0.945 |
| SciPy (cdist full matrix) | — | 103.484 | — | 0.115 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 174.149 | 70.641 | 0.992 | 0.454 |
| Parakeet (FASTQ text pairs to result) | 222.949 | 81.452 | 0.957 | 0.426 |
| Parakeet (read comprehension) | Not run on this backend | 76.026 | — | 0.538 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 426.657 | — | 0.808 |
| Numba (parallel rolling) | — | 591.480 | — | 3.419 |
| Biotite (KmerAlphabet) | — | 4,082.651 | — | 4.217 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.657 | Not run on this backend | 1.083 | — |
| Parakeet (list[str] to result) | 9.055 | 1.641 | 0.315 | 0.133 |
| Parakeet (packed, multicore) | Not run on this backend | 0.561 | — | 0.474 |
| Parakeet (packed, 1T) | Not run on this backend | 10.101 | — | 0.394 |
| Numba (same unitig scoring, parallel) | — | 0.561 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.760 | Not run on this backend | 1.150 | — |
| Parakeet (list[str] to abundance) | 32.500 | 18.186 | 1.170 | 0.711 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 6.822 | — | 0.665 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 116.595 | — | 0.643 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 77.559 | — | 0.603 |
| Numba (parallel EC + EM) | — | 9.668 | — | 3.709 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.145 | 1.714 | 2.825 | 1.114 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 1.743 | — | 1.435 |
| Parakeet (1T) | Not run on this backend | 21.873 | — | 0.025 |
| Numba (parallel, 32T) | — | 41.990 | — | 9.922 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,871.683 | — | 1.870 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 3.002 | 1.012 | 1.371 | 0.652 |
| Parakeet (pandas, dense keys) | 2.836 | 1.204 | 0.746 | 0.485 |
| Parakeet (SeriesGroupBy .agg) | 2.891 | 1.183 | 0.554 | 0.375 |
| Parakeet (pandas, dynamic keys) | 4.888 | 1.963 | 1.345 | 0.646 |
| Parakeet (direct pd.DataFrame) | 5.513 | 2.354 | 1.104 | 0.551 |
| pandas (eager) | — | 14.453 | — | 0.021 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.385 | 2.412 | 1.826 | 0.915 |
| Parakeet (direct pd.DataFrame) | 7.005 | 3.006 | 1.164 | 0.923 |
| pandas (eager) | — | 27.166 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.368 | 1.479 | 1.044 | 0.594 |
| Parakeet (direct pd.DataFrame) | 11.329 | 2.907 | 0.961 | 0.588 |
| pandas (eager) | — | 8.359 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.740 | 1.302 | 0.534 | 0.166 |
| Parakeet (direct pd.DataFrame) | 3.862 | 1.907 | 0.411 | 0.164 |
| pandas (eager) | — | 4.870 | — | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 4.774 | 1.792 | 1.285 | 0.446 |
| Parakeet (direct pd.Series) | 4.963 | 1.919 | 0.680 | 0.446 |
| pandas (eager) | — | 21.846 | — | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.533 | 4.232 | 1.087 | 0.268 |
| Parakeet (direct pd.Series) | 8.713 | 4.380 | 0.451 | 0.269 |
| pandas (eager) | — | 33.388 | — | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.743 | 0.757 | 0.379 | 0.199 |
| Parakeet (direct pd.Series Arrow) | 3.082 | 0.971 | 0.252 | 0.199 |
| pandas (eager, object str) | — | 17.906 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.203 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.128 | 4.576 | 0.558 | 0.302 |
| Parakeet (direct pd.Series Float64) | 12.131 | 5.199 | 0.408 | 0.305 |
| pandas (eager) | — | 22.540 | — | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.357 | 1.175 | 0.347 | 0.209 |
| Parakeet (direct pd.DataFrame) | 3.112 | 1.546 | 0.234 | 0.209 |
| pandas (eager) | — | 18.788 | — | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.739 | 0.161 | 0.229 | 0.134 |
| Python class + NumPy (eager) | — | 3.116 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.186 | 1.913 | 0.201 | 0.110 |
| Parakeet (Alphabet LUT) | 3.468 | 0.641 | 0.195 | 0.108 |
| Parakeet (loop) | 2.713 | Not run on this backend | 0.207 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.264 | — | 0.146 |
| NumPy (broadcast) | — | 6.945 | — | 0.008 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.240 | 0.293 | 1.711 | 0.913 |
| pandas (eager) | — | 0.362 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.953 | 0.469 | 0.281 | 0.156 |
| pandas (eager) | — | 1.306 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.402 | 0.923 | 0.333 | 0.154 |
| pandas (eager) | — | 5.454 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.472 | 0.674 | 0.541 | 0.377 |
| pandas (eager) | — | 3.074 | — | 0.004 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.194 | 0.516 |
| Parakeet (comprehension) | 0.190 | 0.304 |
| Parakeet (par.* combinators) | 0.187 | 0.305 |
| Parakeet (par.map) | 0.196 | 0.305 |
| Parakeet (for loop) | 0.192 | 0.312 |
| Numba (parallel) | 0.088 | 0.877 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.389 | 0.003 |
| scikit-learn (brute) | 3.478 | 0.010 |
| PyKeOps | 0.066 | 3.780 |
| PyTorch (cdist) | 69.975 | 0.071 |
| NumPy | 7.429 | 0.010 |
| JAX jit (blocked GEMM) | 1.320 | 0.103 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.028 | 0.820 |
| Parakeet (par.nn helpers) | 1.013 | 0.628 |
| Parakeet (comprehension) | 1.028 | 0.727 |
| Parakeet (par.* combinators) | 1.012 | 0.706 |
| Parakeet (for loop) | 0.599 | 0.207 |
| Numba (parallel) | 0.084 | 1.131 |
| PyKeOps | 0.164 | 3.821 |
| SciPy (cdist) | 1.303 | 0.004 |
| PyTorch (cdist) | 80.149 | 0.104 |
| NumPy | 7.880 | 0.009 |
| JAX jit (blocked GEMM) | 0.504 | 0.054 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.019 | 0.032 |
| Parakeet (comprehension) | 1.002 | 0.002 |
| Parakeet (par.* combinators) | 0.896 | 0.002 |
| Parakeet (par.map) | 0.891 | 0.001 |
| Parakeet (for loop) | 0.895 | 0.001 |
| Numba (parallel) | 3.433 | 0.003 |
| Faiss (IndexFlatL2) | 0.652 | 0.007 |
| SciPy (cKDTree) | 10.194 | 0.011 |
| scikit-learn (brute) | 116.981 | 0.135 |
| PyKeOps | 5.340 | 0.007 |
| PyTorch (cdist) | 85.024 | 0.060 |
| NumPy | 307.238 | 0.315 |
| JAX jit (blocked GEMM) | 3.300 | 0.063 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.274 | 0.005 |
| Parakeet (par.nn helpers) | 3.238 | 0.004 |
| Parakeet (comprehension) | 3.223 | 0.004 |
| Parakeet (par.* combinators) | 3.221 | 0.004 |
| Parakeet (for loop) | 3.465 | 0.005 |
| Numba (parallel) | 4.828 | 0.011 |
| PyKeOps | 4.594 | 0.006 |
| SciPy (cdist) | 73.107 | 0.079 |
| PyTorch (cdist) | 109.700 | 0.150 |
| NumPy | 319.458 | 0.335 |
| JAX jit (blocked GEMM) | 4.421 | 0.093 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.087 | 0.604 |
| Parakeet (par.nn helpers) | 1.179 | 0.604 |
| Parakeet (par.* combinators) | 1.067 | 0.744 |
| PyTorch SDPA | 143.724 | 0.357 |
| NumPy | 4.898 | 0.019 |
| JAX jit (causal SDPA) | 1.126 | 0.107 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.649 | 0.406 |
| Parakeet (par.nn helpers) | 1.652 | 0.402 |
| Parakeet (par.* combinators) | 1.634 | 0.521 |
| PyTorch (cross_entropy) | 11.999 | 0.011 |
| NumPy | 2.371 | 0.013 |
| JAX jit (blocked logsumexp) | 2.011 | 0.114 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.465 | 0.256 |
| Parakeet (comprehension) | 0.468 | 0.237 |
| Parakeet (NumPy broadcast) | 0.473 | 0.249 |
| Parakeet (for loop) | 0.463 | 0.242 |
| Numba (parallel) | 0.137 | 1.499 |
| Numba (serial) | 0.294 | 0.299 |
| PyTorch (scatter_add) | 0.513 | 0.001 |
| NumPy | 0.736 | 0.001 |
| JAX jit (segment sum) | 0.425 | 0.059 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.38 candidate commit listed below. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

The Google Cloud workers used one hardware thread per physical CPU core on
the N2 machines and one A100 per GPU machine. Each worker ran both revisions
in separate processes with independent caches. We reversed their order
for the BLAS-disabled comparison. CPU and GPU measurements use the same
workload definitions as the preceding release.

The GPU array comparison ran its PyTorch provider in a separate CUDA 13.2
environment. The other GPU workloads used the CUDA 12.9 PyTorch build.
See the [comparison setup](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/README.md#reproducing-the-a100-comparisons)
for the toolkit paths and numerical checks.

<!-- hardware records -->

Measured commit [`45051f08e8a1`](https://github.com/iskandr/parakeet/commit/45051f08e8a1eeb245c50d852e6b391fa69201ed).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.38/benchmarks)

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
| Parakeet (planned) | 0.154 | 0.440 | 0.931 | 0.364 |
| Parakeet (source order) | 0.150 | 0.458 | 0.391 | 0.160 |
| JAX jit (factored) | 0.158 | 0.593 | 0.209 | 0.132 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.122 | 0.374 | 0.657 | 0.130 |
| Parakeet (source order) | 0.883 | 0.209 | 0.507 | 0.115 |
| JAX jit (factored) | 0.106 | 0.084 | 0.208 | 0.039 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.128 | 0.311 | 0.669 | 0.147 |
| Parakeet (source order) | 0.962 | 0.327 | 0.541 | 0.132 |
| JAX jit (factored) | 0.097 | 0.297 | 0.140 | 0.053 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.226 | 8.029 | 1.268 | 0.176 |
| Parakeet (separate projections) | 0.231 | 0.547 | 1.885 | 0.165 |
| JAX jit (factored) | 0.292 | 1.620 | 6.160 | 0.063 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.121 | Not run on this backend | 0.396 | — |
| Parakeet (NVRTC) | 0.133 | Not run on this backend | 0.122 | — |
| JAX jit | 0.180 | 0.213 | 0.109 | 0.013 |
| Parakeet (CPU) | Not run on this backend | 0.261 | — | 0.254 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.480 | 2.058 | 0.957 | 0.547 |
| JAX jit (sorted segment reductions) | 0.516 | 5.246 | 0.337 | 0.196 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.465 | 1.723 | 0.394 | 0.284 |
| JAX jit (rolling hyperplane JVP) | 2.818 | 4.674 | 0.152 | 0.194 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.541 | 1.632 | 0.651 | 0.520 |
| JAX jit (rolling hyperplanes) | 3.295 | 1.734 | 0.165 | 0.146 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.011 | 0.325 | 0.627 | 0.412 |
| Parakeet (Arrow input) | 1.788 | 0.867 | 0.453 | 0.381 |
| pandas Categorical | — | 0.079 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.125 | 0.169 | 0.211 | 0.106 |
| JAX jit (static dictionary) | 0.133 | 0.087 | 0.211 | 0.130 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.213 | 0.555 | 0.452 | 0.311 |
| JAX jit (packed gather) | 0.153 | 0.221 | 0.103 | 0.053 |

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
| Parakeet | 0.498 | 0.932 | 2.598 | 0.322 |
| PyTorch matmul | 0.044 | 41.949 | 0.000 | 0.042 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.503 | 0.612 | 1.808 | 0.585 |
| PyTorch matmul | 0.075 | 9.889 | 0.000 | 0.010 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.517 | 1.257 | 2.506 | 0.240 |
| PyTorch matmul | 0.036 | 0.348 | 0.000 | 0.007 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.520 | 0.434 | 1.662 | 0.434 |
| PyTorch matmul | 0.076 | 0.087 | 0.000 | 0.001 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.738 | 1.265 | 0.006 | 0.359 |
| PyTorch eager | 0.489 | 1.250 | 0.001 | 0.001 |
| torch.compile | 0.572 | 0.393 | 1.559 | 1.749 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 9.254 | 18.392 | 9.318 | 5.115 |
| PyTorch eager | 6.538 | 10.640 | 0.007 | 0.015 |
| torch.compile | 3.038 | 6.270 | 11.523 | 5.122 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.518 | 0.697 | 3.589 | 0.853 |
| PyTorch eager | 0.083 | 0.105 | 0.104 | 0.033 |
| torch.compile | 0.186 | 0.144 | 6.521 | 14.372 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.589 | 1.201 | 3.616 | 0.599 |
| xarray with CuPy | 0.717 | — | 0.389 | — |
| xarray with NumPy | — | 5.303 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.885 | 1.252 | 0.703 | 0.451 |
| xarray with CuPy | 1.054 | — | 0.157 | — |
| xarray with NumPy | — | 7.996 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.281 | 0.999 | 0.505 | 0.268 |
| CuPy sparse | 0.717 | — | 10.450 | — |
| SciPy sparse | — | 6.295 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.279 | 0.537 | 0.571 | 0.320 |
| CuPy | 2.167 | — | 7.298 | — |
| Parakeet (Arrow batch to result) | 2.202 | 1.267 | 0.003 | 0.002 |
| NumPy | — | 0.649 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.927 | 5.347 | 4.170 | 0.734 |
| CuPy | 1.203 | — | 1.244 | — |
| NumPy | — | 3.546 | — | 0.004 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.664 | 0.422 | 2.349 | 0.838 |
| CuPy | 1.103 | — | 1.972 | — |
| NumPy | — | 2.201 | — | 0.004 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.376 | 0.442 | 0.769 | 0.600 |
| CuPy | 0.651 | — | 1.264 | — |
| NumPy | — | 0.692 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 0.425 | 1.325 | 0.485 |
| CuPy | 0.395 | — | 0.363 | — |
| NumPy | — | 0.435 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.390 | 0.733 | 1.038 | 0.808 |
| CuPy | 1.093 | — | 0.113 | — |
| NumPy | — | 1.231 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.238 | 0.159 | 1.130 | 0.279 |
| CuPy | 0.151 | — | 0.294 | — |
| NumPy | — | 0.430 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.353 | 0.029 | 0.242 | 0.117 |
| RDKit bulk (CPU) | 0.034 | 0.022 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 13.071 | 7.637 | 0.013 | 0.008 |
| RDKit parse and bulk (CPU) | 7.618 | 4.825 | 0.008 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.38/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.247 | 0.361 | 0.643 | 0.383 |
| JAX ragged_dot | 0.249 | 2.788 | 3.543 | 0.067 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.223 | 0.175 | 0.261 | 0.152 |
| CuPy | 0.542 | — | 0.695 | — |
| NumPy | — | 1.460 | — | 0.002 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.161 | 0.227 | 0.120 |
| CuPy | 0.309 | — | 0.210 | — |
| NumPy | — | 0.673 | — | 0.001 |

<!-- end measurements -->
