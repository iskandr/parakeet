# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.18 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.18) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.550 | 433.733 | 1.113 | 1.382 |
| Parakeet (comprehension) | 29.554 | 439.679 | 0.310 | 0.863 |
| Parakeet (par.* combinators) | 31.405 | 359.428 | 0.791 | 0.760 |
| Parakeet (par.map) | 29.553 | 433.835 | 0.307 | 0.817 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.352 | — | 0.252 | — |
| torch.compile | 17.478 | — | 6.109 | — |
| torch.compile (broadcast) | 73.461 | — | 6.915 | — |
| JAX jit | 130.156 | — | 0.369 | — |
| JAX jit (blocked GEMM) | 24.606 | 645.358 | 2.440 | 0.835 |
| Faiss (IndexFlatL2) | 18.214 | 1,784.995 | 0.106 | 2.085 |
| PyKeOps | 42.672 | 1,315.649 | 0.190 | 7.910 |
| Numba (parallel) | — | 1,655.885 | — | 2.932 |
| SciPy (cKDTree) | — | 2,908.763 | — | 3.070 |
| scikit-learn (brute) | — | 12,842.269 | — | 12.930 |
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
| Parakeet (NumPy style) · untiled | 8.869 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.486 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.964 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.521 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.143 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.534 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.201 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.579 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.992 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.821 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.362 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.748 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.489 | 2,491.743 | 1.933 | 2.930 |
| Parakeet (par.nn helpers) | 68.150 | 3,096.621 | 0.366 | 2.788 |
| Parakeet (comprehension) | 68.258 | 2,956.769 | 1.008 | 3.446 |
| Parakeet (par.* combinators) | 68.332 | 3,113.074 | 0.362 | 3.246 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.763 | — | 0.091 | — |
| torch.compile | 34.570 | — | 4.024 | — |
| torch.compile (broadcast) | 90.749 | — | 3.390 | — |
| JAX jit | 148.115 | — | 5.806 | — |
| JAX jit (blocked GEMM) | 48.982 | 5,100.219 | 1.430 | 6.014 |
| PyKeOps | 46.453 | 3,087.292 | 0.148 | 10.809 |
| Numba (parallel) | — | 2,736.209 | — | 5.163 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.075 | 605.501 | 2.749 | 1.435 |
| Parakeet (par.nn helpers) | 19.969 | 600.761 | 0.279 | 1.543 |
| Parakeet (par.* combinators) | 14.716 | 609.202 | 2.664 | 1.538 |
| CuPy | 123.066 | — | 4.952 | — |
| PyTorch SDPA | 12.702 | 99,112.667 | 0.071 | 113.794 |
| torch.compile | 12.758 | — | 0.123 | — |
| JAX jit | 22.394 | — | 3.094 | — |
| JAX jit (causal SDPA) | 22.443 | 2,076.573 | 0.553 | 1.885 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.385 | 20.392 | 0.449 | 0.392 |
| Parakeet (comprehension) | 13.380 | 23.139 | 0.382 | 0.370 |
| Parakeet (NumPy broadcast) | 13.387 | 21.844 | 0.296 | 0.371 |
| Parakeet (for loop) | 13.391 | 22.293 | 0.333 | 0.351 |
| CuPy | 26.353 | — | 0.955 | — |
| PyTorch (scatter_add) | 26.347 | 72.087 | 0.066 | 0.076 |
| torch.compile | 13.229 | — | 1.139 | — |
| JAX jit | 13.217 | — | 0.204 | — |
| JAX jit (segment sum) | 25.390 | 71.398 | 0.164 | 0.186 |
| Numba (parallel) | — | 11.725 | — | 2.947 |
| Numba (serial) | — | 44.041 | — | 0.424 |
| NumPy | — | 151.159 | — | 0.124 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 111.822 | Not run on this backend | 1.529 | — |
| Parakeet (BFS->DFS, CUDA) | 117.954 | Not run on this backend | 1.275 | — |
| XGBoost (CUDA hist, 1 tree) | 6.776 | — | 0.077 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 22.453 | — | 1.026 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.332 | — | 1.121 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 22.315 | — | 0.948 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.857 | — | 1.351 |
| scikit-learn (HistGB) | — | 80.075 | — | 0.235 |
| LightGBM (1 tree) | — | 4.463 | — | 0.043 |
| XGBoost (hist, 1 tree) | — | 4.144 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 69.433 | Not run on this backend | 0.072 | — |
| Parakeet (BFS->DFS, CUDA) | 75.202 | Not run on this backend | 0.077 | — |
| XGBoost (CUDA hist, 1 tree) | 8.170 | — | 0.009 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.304 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.870 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.734 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.396 | — | 0.007 |
| scikit-learn (HistGB) | — | 62.990 | — | 0.076 |
| LightGBM (1 tree) | — | 7.944 | — | 0.028 |
| XGBoost (hist, 1 tree) | — | 3.429 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.576 | 2,477.718 | 2.237 | 2.844 |
| Parakeet (par.nn helpers) | 37.534 | 2,442.230 | 0.255 | 2.676 |
| Parakeet (par.* combinators) | 37.332 | 2,331.070 | 0.611 | 3.032 |
| CuPy | 74.780 | — | 0.645 | — |
| PyTorch (cross_entropy) | 21.360 | 829.103 | 0.022 | 0.909 |
| torch.compile | 12.303 | — | 2.070 | — |
| JAX jit | 16.187 | — | 4.672 | — |
| JAX jit (blocked logsumexp) | 21.456 | 1,910.401 | 0.846 | 2.062 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.899 | 38.506 | 0.558 | 0.190 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.090 | 35.637 | 9.069 | 8.875 | 4.9e-08 | 1e-07 | 123 |
| Parakeet par.nn.Module FP32 | 2.182 | 32.735 | 4.842 | 8.356 | 4.4e-08 | 1.1e-07 | 100 |
| Parakeet NumPy functional TF32 | 2.150 | Not run on this backend | 10.053 | — | 7.5e-05 | — | 113 |
| Parakeet par.nn.Module TF32 | 1.922 | Not run on this backend | 7.176 | — | 7.5e-05 | — | 102 |
| torch.compile FP32 | 3.070 | 56.797 | 14.980 | 24.072 | 6.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.218 | — | 5.223 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.222 | — | 8.547 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.864 | 32.638 | 17.213 | 1.274 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.521 | — | 5.637 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.354 | 199.046 | 0.057 | 0.714 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.007 | 375.298 | 9.103 | 15.017 | 1.5e-07 | 2.1e-07 | 196 |
| Parakeet par.nn.Module FP32 | 13.902 | 315.764 | 6.677 | 13.841 | 1.5e-07 | 2.1e-07 | 177 |
| Parakeet NumPy functional TF32 | 6.617 | Not run on this backend | 9.366 | — | 7.9e-05 | — | 208 |
| Parakeet par.nn.Module TF32 | 6.580 | Not run on this backend | 6.842 | — | 7.9e-05 | — | 189 |
| torch.compile FP32 | 8.337 | 137.019 | 10.842 | 12.080 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.399 | — | 8.750 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 5.171 | — | 9.162 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.122 | 292.337 | 27.120 | 1.195 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.120 | — | 7.367 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.817 | 1,077.133 | 0.086 | 1.673 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 55.171 | 1,647.617 | 9.533 | 25.830 | 1.8e-07 | 1.2e-07 | 297 |
| Parakeet par.nn.Module FP32 | 54.134 | 1,409.333 | 9.340 | 26.351 | 1.8e-07 | 1.3e-07 | 270 |
| Parakeet NumPy functional TF32 | 19.956 | Not run on this backend | 10.108 | — | 8.1e-05 (4 outlier leaves) | — | 291 |
| Parakeet par.nn.Module TF32 | 22.888 | Not run on this backend | 9.166 | — | 8.2e-05 (5 outlier leaves) | — | 264 |
| torch.compile FP32 | 44.163 | 817.288 | 14.457 | 16.879 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.514 | — | 11.855 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.140 | — | 10.391 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.163 | 1,128.214 | 29.393 | 2.403 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.226 | — | 8.050 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.18/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.165 | 0.635 |
| Parakeet TF32 PTX | 6.435 | 17.688 |
| Parakeet TF32 NVRTC | 6.404 | 12.811 |
| Parakeet TF32 nvcc | 6.045 | 12.674 |
| torch.compile FP32 | 9.501 | 2.005 |
| torch.compile TF32 | 5.088 | 0.699 |
| torch.compile SDPA TF32 | 5.167 | 0.671 |
| JAX jit FP32 | 11.758 | 26.471 |
| JAX jit TF32 | 6.129 | 7.120 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.462 | 2,264.834 | 0.580 | 4.003 |
| Parakeet (2D comprehension) | 24.358 | 2,225.482 | 0.316 | 2.369 |
| PyTorch (CUDA eager) | 301.768 | — | 0.399 | — |
| PyTorch (CUDA torch.compile) | 16.273 | — | 99.442 | — |
| JAX (CUDA jit) | 25.115 | — | 6.091 | — |
| Numba (parallel) | — | 1,141.764 | — | 2.074 |
| PyTorch (shifted stencil) | — | 15,484.170 | — | 16.128 |
| JAX (jit shifted stencil) | — | 2,161.463 | — | 3.257 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.114 | 1,374.638 | 2.677 | 2.299 |
| Parakeet (online parfor, O(N) mem) | 847.112 | 1,982.197 | 1.338 | 2.785 |
| PyTorch (CUDA eager) | 46.332 | — | 0.402 | — |
| PyTorch (CUDA torch.compile) | 16.075 | — | 26.451 | — |
| JAX (CUDA jit) | 12.354 | — | 3.160 | — |
| SciPy (cdist + logsumexp) | — | 23,309.301 | — | 23.401 |
| Numba (parallel online) | — | 1,103.559 | — | 3.037 |
| PyTorch (cdist + logsumexp) | — | 2,789.436 | — | 2.868 |
| JAX (jit + logsumexp) | — | 1,926.241 | — | 1.419 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.725 | 625.296 | 0.268 | 0.814 |
| Parakeet (NumPy vectorized) | 10.452 | 673.397 | 0.554 | 1.091 |
| PyTorch (CUDA eager) | 871.205 | — | 0.872 | — |
| JAX (CUDA jit) | 34.517 | — | 0.231 | — |
| NumPy (vectorized RK4) | — | 26,483.853 | — | 25.878 |
| Numba (parallel) | — | 612.797 | — | 1.345 |
| PyTorch (vectorized RK4) | — | 9,354.920 | — | 8.274 |
| JAX (jit + fori_loop) | — | 5,410.196 | — | 5.036 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.427 | 861.131 | 1.443 | 1.339 |
| Parakeet (par.value_and_grad) | 67.933 | 2,713.855 | 0.806 | 2.427 |
| Parakeet (closed-form grad) | 68.038 | 2,578.828 | 0.649 | 3.079 |
| PyTorch (CUDA autograd) | 35.093 | — | 0.334 | — |
| JAX (CUDA jit + value_and_grad) | 31.294 | — | 0.506 | — |
| NumPy (vectorized GD) | — | 1,930.095 | — | 2.598 |
| Numba (parallel) | — | 125.569 | — | 1.550 |
| PyTorch (autograd GD) | — | 6,834.112 | — | 6.419 |
| JAX (jit + value_and_grad) | — | 4,045.622 | — | 4.443 |
| scikit-learn (L-BFGS solver) | — | 672.794 | — | 0.490 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.354 | 23.093 | 0.324 | 0.708 |
| JAX (sorted segment sum) | 6.887 | — | 0.184 | — |
| Parakeet (comprehension) | Not run on this backend | 18.834 | — | 0.324 |
| Parakeet (loop, 1T) | Not run on this backend | 25.017 | — | 0.342 |
| SciPy (scipy.sparse CSR) | — | 63.050 | — | 0.061 |
| Numba (parallel) | — | 17.427 | — | 1.146 |
| PyTorch (sparse CSR mm) | — | 23.922 | — | 0.037 |
| JAX (jit segment_sum) | — | 167.964 | — | 0.402 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.066 | 1.606 | 0.366 | 0.267 |
| JAX (batched anti-diagonals) | 4.157 | — | 0.167 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.195 | — | 0.264 |
| Numba (parallel) | — | 0.915 | — | 1.105 |
| NumPy (anti-diagonal batched) | — | 1,043.412 | — | 1.037 |
| PyTorch (anti-diagonal batched) | — | 161.601 | — | 0.148 |
| JAX (vmap + lax.scan) | — | 57.693 | — | 0.409 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.109 | 2.482 | 0.400 | 0.281 |
| JAX (jit + lax.scan) | 3.147 | 31.842 | 0.147 | 0.226 |
| NumPy (batched vectorized) | — | 365.413 | — | 0.385 |
| Numba (parallel) | — | 2.714 | — | 1.702 |
| PyTorch (batched vectorized) | — | 51.096 | — | 0.056 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.241 | 5.779 | 0.493 | 2.183 |
| Parakeet (par.map) | 0.235 | Not run on this backend | 0.273 | — |
| Parakeet (comprehension) | 0.231 | 4.556 | 0.252 | 0.225 |
| PyTorch (torch.compile) | 0.142 | — | 3.059 | — |
| PyTorch (eager) | 0.664 | — | 0.065 | — |
| JAX (jit) | 0.377 | — | 0.195 | — |
| Parakeet (par operators) | Not run on this backend | 4.578 | — | 0.276 |
| Parakeet (loop, 1T) | Not run on this backend | 4.751 | — | 0.231 |
| NumPy (broadcast) | — | 145.206 | — | 0.197 |
| Numba (parallel) | — | 2.070 | — | 1.006 |
| Numba (1T) | — | 89.849 | — | 0.351 |
| PyTorch (CPU) | — | 1,269.095 | — | 1.540 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.188 | Not run on this backend | 0.232 | — |
| Parakeet (comprehension) | 0.182 | 3.634 | 0.267 | 0.209 |
| JAX (jit) | 4.373 | — | 0.145 | — |
| Parakeet (par operators) | Not run on this backend | 3.556 | — | 0.214 |
| Parakeet (loop, 1T) | Not run on this backend | 91.641 | — | 0.265 |
| NumPy (vectorized) | — | 1,125.107 | — | 0.814 |
| Numba (parallel) | — | 6.210 | — | 0.627 |
| Numba (1T) | — | 84.952 | — | 0.319 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.404 | Not run on this backend | 0.465 | — |
| Parakeet (NumPy) | 0.410 | 2.155 | 0.449 | 0.254 |
| Parakeet (comprehension) | 0.409 | 1.764 | 0.464 | 0.263 |
| PyTorch (torch.compile) | 0.492 | — | 1.230 | — |
| JAX (jit) | 0.481 | — | 1.591 | — |
| Parakeet (par operators) | Not run on this backend | 1.463 | — | 0.254 |
| Parakeet (loop, 1T) | Not run on this backend | 19.504 | — | 0.358 |
| NumPy (broadcast) | — | 1,029.504 | — | 0.998 |
| Numba (parallel) | — | 6.983 | — | 0.603 |
| PyTorch (broadcast) | — | 419.831 | — | 0.488 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.509 | 9.683 | 0.367 | 0.368 |
| Parakeet (par.parfor) | 0.508 | Not run on this backend | 0.294 | — |
| Parakeet (comprehension) | 0.699 | 19.620 | 0.407 | 0.395 |
| PyTorch (torch.compile) | 0.292 | — | 4.322 | — |
| JAX (jit) | 2.182 | — | 0.090 | — |
| Parakeet (par operators) | Not run on this backend | 13.828 | — | 0.344 |
| Parakeet (loop, 1T) | Not run on this backend | 17.893 | — | 0.292 |
| NumPy (slicing) | — | 26.468 | — | 0.028 |
| Numba (parallel) | — | 1.858 | — | 0.575 |
| PyTorch (conv2d) | — | 62.121 | — | 0.126 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.381 | Not run on this backend | 0.414 | — |
| JAX (associative_scan) | 0.887 | — | 1.528 | — |
| Parakeet (parallel scan) | Not run on this backend | 17.507 | — | 0.290 |
| Parakeet (SciPy lfilter) | Not run on this backend | 14.836 | — | 0.402 |
| Parakeet (1T) | Not run on this backend | 31.105 | — | 0.231 |
| SciPy (lfilter) | — | 64.725 | — | 0.067 |
| Numba (1T) | — | 24.666 | — | 0.192 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.461 | 13.877 | 0.840 | 0.564 |
| Parakeet (comprehension) | 1.468 | 21.575 | 0.732 | 0.543 |
| PyTorch (torch.compile) | 0.469 | — | 2.201 | — |
| JAX (jit) | 0.893 | — | 0.451 | — |
| Parakeet (loop, 1T) | Not run on this backend | 89.674 | — | 0.440 |
| NumPy (matmul + add.at) | — | 136.976 | — | 0.135 |
| Numba (parallel) | — | 11.432 | — | 3.454 |
| PyTorch (cdist + scatter) | — | 298.939 | — | 0.324 |
| scikit-learn (KMeans, 1 iter) | — | 57.955 | — | 0.106 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.18/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.283 | Not run on this backend | 0.533 | — |
| Parakeet (Biotite sequences to score) | 15.058 | 4.859 | 0.757 | 0.628 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.270 | — | 0.372 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.732 | — | 0.572 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.044 | — | 0.659 |
| Biopython (C PairwiseAligner) | — | 15.505 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.523 | — | 0.026 |
| parasail (C SIMD) | — | 13.589 | — | 0.014 |
| Numba (parallel) | — | 0.435 | — | 1.358 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.919 | Not run on this backend | 0.834 | — |
| Parakeet (list[str] to result) | 4.309 | 2.092 | 0.609 | 0.361 |
| Parakeet (pandas Arrow strings to result) | 4.591 | 1.602 | 0.357 | 0.383 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.973 | — | 0.833 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.888 | — | 0.344 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.612 | — | 0.276 |
| edlib (C++ Myers) | — | 7.399 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.157 | — | 0.005 |
| Numba (parallel) | — | 0.177 | — | 2.746 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.325 | Not run on this backend | 1.524 | — |
| PyTorch (torch.compile float32) | 0.773 | — | 2.635 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 48.007 | — | 2.336 |
| Parakeet (tiled, 1T) | Not run on this backend | 59.258 | — | 0.505 |
| Parakeet (naive loop, 1T) | Not run on this backend | 59.079 | — | 0.255 |
| RDKit (C++ BulkTanimoto) | — | 316.712 | — | 0.314 |
| Numba (parallel) | — | 1.845 | — | 0.873 |
| SciPy (cdist jaccard) | — | 8,023.906 | — | 7.941 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.849 | Not run on this backend | 4.314 | — |
| Parakeet (comprehension) | 0.985 | Not run on this backend | 4.405 | — |
| Parakeet (Biotite atoms to result) | 1.685 | Not run on this backend | 4.265 | — |
| PyTorch (batched SVD) | 1.797 | 8.002 | 0.814 | 0.022 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.045 | — | 3.696 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.943 | — | 2.977 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.409 | — | 2.571 |
| NumPy (batched SVD) | — | 28.821 | — | 0.029 |
| Biotite (batched f32) | — | 27.739 | — | 0.030 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.098 | — | 3.056 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.407 | Not run on this backend | 0.275 | — |
| PyTorch (scatter_add) | 0.876 | — | 0.031 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 23.209 | — | 0.326 |
| Parakeet (scatter, 1T) | Not run on this backend | 23.237 | — | 0.240 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.907 | — | 0.228 |
| NumPy (6× bincount) | — | 37.816 | — | 0.050 |
| Numba (1T) | — | 7.951 | — | 0.296 |
| Numba (parallel) | — | 87.151 | — | 3.476 |
| PyTorch (scatter) | — | 30.305 | — | 0.026 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.189 | 1.983 | 0.616 | 0.414 |
| Parakeet (par.parfor) | 0.181 | 1.135 | 0.367 | 0.304 |
| Parakeet (NumPy) | 0.375 | 6.764 | 1.399 | 1.589 |
| Parakeet (Biotite atoms to result) | 1.694 | Not run on this backend | 5.285 | — |
| PyTorch (torch.compile) | 0.107 | — | 1.912 | — |
| JAX (jit) | 0.341 | — | 0.452 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.753 | — | 0.295 |
| NumPy (broadcast) | — | 36.021 | — | 0.041 |
| Biotite (dihedral) | — | 42.794 | — | 0.044 |
| Numba (parallel) | — | 0.408 | — | 1.004 |
| PyTorch (vectorized) | — | 14.487 | — | 0.017 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.585 | — | 4.694 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.688 | Not run on this backend | 0.428 | — |
| Parakeet (filter_pairs) | 3.193 | Not run on this backend | 0.501 | — |
| Parakeet (Biotite atoms to result) | 5.130 | 3.908 | 0.379 | 0.350 |
| PyTorch (cdist + nonzero) | 0.901 | — | 0.036 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.529 | — | 0.912 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.029 | — | 0.299 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.975 | — | 0.284 |
| Parakeet (loop, 1T) | Not run on this backend | 18.545 | — | 0.292 |
| SciPy (cKDTree.query_pairs) | — | 5.920 | — | 0.011 |
| Biotite (CellList) | — | 8.328 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.580 | — | 1.326 |
| SciPy (cdist full matrix) | — | 118.287 | — | 0.127 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 132.617 | 188.718 | 0.772 | 0.665 |
| Parakeet (FASTQ text pairs to result) | 216.843 | 203.564 | 0.840 | 0.612 |
| Parakeet (read comprehension) | Not run on this backend | 203.000 | — | 0.798 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 698.835 | — | 1.095 |
| Numba (parallel rolling) | — | 564.015 | — | 4.717 |
| Biotite (KmerAlphabet) | — | 5,716.639 | — | 12.186 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.805 | Not run on this backend | 1.393 | — |
| Parakeet (list[str] to result) | 7.106 | 3.832 | 0.279 | 0.208 |
| Parakeet (packed, multicore) | Not run on this backend | 1.086 | — | 0.655 |
| Parakeet (packed, 1T) | Not run on this backend | 10.210 | — | 0.575 |
| Numba (same unitig scoring, parallel) | — | 0.341 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 16.914 | Not run on this backend | 0.898 | — |
| Parakeet (list[str] to abundance) | 62.504 | 71.553 | 1.397 | 1.000 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 12.461 | — | 0.828 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 155.774 | — | 0.778 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 85.914 | — | 0.698 |
| Numba (parallel EC + EM) | — | 14.903 | — | 5.503 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.351 | 5.415 | 2.161 | 1.205 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.697 | — | 2.082 |
| Parakeet (1T) | Not run on this backend | 26.807 | — | 0.035 |
| Numba (parallel, 32T) | — | 36.458 | — | 14.300 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,247.063 | — | 2.262 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.316 | 2.000 | 0.756 | 0.867 |
| Parakeet (pandas, dense keys) | 1.334 | 2.256 | 0.464 | 1.105 |
| Parakeet (SeriesGroupBy .agg) | 1.339 | 2.916 | 0.319 | 0.644 |
| Parakeet (pandas, dynamic keys) | 9.764 | 14.604 | 0.929 | 1.184 |
| Parakeet (direct pd.DataFrame) | 10.269 | 20.411 | 0.633 | 1.219 |
| pandas (eager) | — | 27.281 | — | 0.038 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 51.836 | 117.172 | 1.058 | 1.701 |
| Parakeet (direct pd.DataFrame) | 50.608 | 98.617 | 0.911 | 1.704 |
| pandas (eager) | — | 59.145 | — | 0.060 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 17.363 | 24.415 | 0.683 | 1.393 |
| Parakeet (direct pd.DataFrame) | 20.126 | 26.953 | 0.620 | 0.903 |
| pandas (eager) | — | 8.893 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.000 | 1.936 | 0.362 | 0.415 |
| Parakeet (direct pd.DataFrame) | 1.696 | 3.445 | 0.235 | 0.376 |
| pandas (eager) | — | 5.363 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.754 | 2.152 | 0.585 | 1.219 |
| Parakeet (direct pd.Series) | 6.799 | 2.934 | 0.425 | 0.758 |
| pandas (eager) | — | 23.450 | — | 0.039 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 16.129 | 6.703 | 0.579 | 0.604 |
| Parakeet (direct pd.Series) | 14.182 | 6.135 | 0.393 | 0.409 |
| pandas (eager) | — | 43.867 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.105 | 1.813 | 0.340 | 0.476 |
| Parakeet (direct pd.Series Arrow) | 1.294 | 2.111 | 0.227 | 0.324 |
| pandas (eager, object str) | — | 18.128 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.592 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.467 | 9.985 | 0.428 | 0.743 |
| Parakeet (direct pd.Series Float64) | 8.433 | 12.446 | 0.331 | 0.414 |
| pandas (eager) | — | 28.186 | — | 0.038 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.254 | 2.294 | 0.280 | 0.396 |
| Parakeet (direct pd.DataFrame) | 1.667 | 3.104 | 0.203 | 0.319 |
| pandas (eager) | — | 21.597 | — | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.923 | 0.362 | 0.213 | 0.253 |
| Python class + NumPy (eager) | — | 1.567 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.562 | 2.499 | 0.185 | 0.194 |
| Parakeet (Alphabet LUT) | 1.626 | 1.304 | 0.181 | 0.192 |
| Parakeet (loop) | 1.107 | Not run on this backend | 0.192 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.468 | — | 0.228 |
| NumPy (broadcast) | — | 5.856 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.317 | 1.694 | 1.067 | 1.374 |
| pandas (eager) | — | 0.458 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.002 | 0.791 | 0.252 | 0.265 |
| pandas (eager) | — | 0.996 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.382 | 1.903 | 0.286 | 0.331 |
| pandas (eager) | — | 4.624 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.938 | 1.777 | 0.323 | 0.438 |
| pandas (eager) | — | 5.870 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.405 | 0.959 |
| Parakeet (comprehension) | 0.683 | 0.485 |
| Parakeet (par.* combinators) | 0.406 | 0.440 |
| Parakeet (par.map) | 0.428 | 0.500 |
| Parakeet (for loop) | 0.405 | 0.450 |
| Numba (parallel) | 0.064 | 1.150 |
| Faiss (IndexFlatL2) | 0.076 | 0.015 |
| SciPy (cKDTree) | 10.480 | 0.011 |
| scikit-learn (brute) | 1.496 | 0.020 |
| PyKeOps | 3.997 | 7.135 |
| PyTorch (cdist) | 268.817 | 0.300 |
| NumPy | 9.512 | 0.028 |
| JAX jit (blocked GEMM) | 0.637 | 0.258 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.140 | 0.489 |
| Parakeet (par.nn helpers) | 1.758 | 0.353 |
| Parakeet (comprehension) | 1.046 | 0.367 |
| Parakeet (par.* combinators) | 1.049 | 0.315 |
| Parakeet (for loop) | 1.081 | 0.350 |
| Numba (parallel) | 5.992 | 2.178 |
| PyKeOps | 0.446 | 6.973 |
| SciPy (cdist) | 1.594 | 0.011 |
| PyTorch (cdist) | 269.816 | 0.268 |
| NumPy | 9.949 | 0.015 |
| JAX jit (blocked GEMM) | 0.916 | 0.097 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.668 | 0.002 |
| Parakeet (comprehension) | 2.217 | 0.003 |
| Parakeet (par.* combinators) | 1.732 | 0.002 |
| Parakeet (par.map) | 2.125 | 0.004 |
| Parakeet (for loop) | 1.623 | 0.003 |
| Numba (parallel) | 10.462 | 0.014 |
| Faiss (IndexFlatL2) | 1.664 | 0.010 |
| SciPy (cKDTree) | 18.060 | 0.024 |
| scikit-learn (brute) | 20.846 | 0.025 |
| PyKeOps | 6.014 | 0.009 |
| PyTorch (cdist) | 283.949 | 0.311 |
| NumPy | 273.071 | 0.277 |
| JAX jit (blocked GEMM) | 10.017 | 0.118 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.166 | 0.007 |
| Parakeet (par.nn helpers) | 5.459 | 0.006 |
| Parakeet (comprehension) | 5.203 | 0.006 |
| Parakeet (par.* combinators) | 5.128 | 0.006 |
| Parakeet (for loop) | 4.866 | 0.006 |
| Numba (parallel) | 4.638 | 0.005 |
| PyKeOps | 4.761 | 0.007 |
| SciPy (cdist) | 78.754 | 0.081 |
| PyTorch (cdist) | 333.769 | 0.348 |
| NumPy | 294.708 | 0.300 |
| JAX jit (blocked GEMM) | 11.705 | 0.114 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.614 | 0.753 |
| Parakeet (par.nn helpers) | 1.522 | 0.755 |
| Parakeet (par.* combinators) | 1.451 | 0.884 |
| PyTorch SDPA | 668.726 | 0.657 |
| NumPy | 10.577 | 0.057 |
| JAX jit (causal SDPA) | 3.486 | 0.106 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.275 | 0.395 |
| Parakeet (par.nn helpers) | 1.588 | 0.381 |
| Parakeet (par.* combinators) | 1.457 | 0.439 |
| PyTorch (cross_entropy) | 0.501 | 0.017 |
| NumPy | 3.633 | 0.004 |
| JAX jit (blocked logsumexp) | 3.973 | 0.143 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.634 | 0.336 |
| Parakeet (comprehension) | 0.497 | 0.339 |
| Parakeet (NumPy broadcast) | 0.400 | 0.347 |
| Parakeet (for loop) | 0.454 | 0.354 |
| Numba (parallel) | 0.221 | 2.958 |
| Numba (serial) | 0.296 | 0.393 |
| PyTorch (scatter_add) | 0.507 | 0.001 |
| NumPy | 0.711 | 0.001 |
| JAX jit (segment sum) | 1.152 | 0.131 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.18 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`29aeb8a8e0f9`](https://github.com/iskandr/parakeet/commit/29aeb8a8e0f94b4f45e0509b8e4814e903b0cf8f).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.18/benchmarks)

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
| Parakeet (planned) | 0.168 | 0.702 | 0.773 | 0.660 |
| Parakeet (source order) | 0.163 | 0.768 | 0.302 | 0.233 |
| JAX jit (factored) | 0.316 | 1.197 | 0.200 | 0.164 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.109 | 0.275 | 0.519 | 0.219 |
| Parakeet (source order) | 0.841 | 0.489 | 0.402 | 0.193 |
| JAX jit (factored) | 0.222 | 0.139 | 0.165 | 0.101 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.536 | 0.516 | 0.238 |
| Parakeet (source order) | 0.926 | 0.861 | 0.430 | 0.223 |
| JAX jit (factored) | 0.263 | 0.611 | 0.146 | 0.077 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.226 | 1.827 | 1.030 | 0.232 |
| Parakeet (separate projections) | 0.227 | 4.425 | 1.416 | 0.230 |
| JAX jit (factored) | 0.381 | 4.806 | 3.834 | 0.092 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.115 | Not run on this backend | 0.221 | — |
| Parakeet (NVRTC) | 0.114 | Not run on this backend | 0.084 | — |
| JAX jit | 0.280 | 0.724 | 0.080 | 0.019 |
| Parakeet (CPU) | Not run on this backend | 0.382 | — | 0.377 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.347 | 5.043 | 0.804 | 0.913 |
| JAX jit (sorted segment reductions) | 0.555 | 6.445 | 0.401 | 0.564 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.423 | 2.438 | 0.350 | 0.348 |
| JAX jit (rolling hyperplane JVP) | 3.219 | 9.274 | 0.203 | 0.354 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.508 | 0.634 | 0.592 | 0.764 |
| JAX jit (rolling hyperplanes) | 3.378 | 3.988 | 0.238 | 0.436 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.803 | 2.598 | 0.492 | 0.710 |
| Parakeet (Arrow input) | 3.836 | 10.544 | 0.288 | 0.239 |
| pandas Categorical | — | 0.112 | — | 0.003 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.108 | 3.566 | 0.213 | 0.200 |
| JAX jit (static dictionary) | 0.278 | 0.515 | 0.087 | 0.122 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.180 | 1.450 | 0.433 | 0.645 |
| JAX jit (packed gather) | 0.246 | 3.008 | 0.109 | 0.146 |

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
| Parakeet | 0.368 | 7.057 | 2.044 | 0.348 |
| PyTorch matmul | 0.043 | 75.802 | 0.190 | 0.093 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.365 | 3.021 | 1.300 | 0.312 |
| PyTorch matmul | 0.072 | 7.349 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.366 | 3.024 | 2.016 | 0.298 |
| PyTorch matmul | 0.034 | 76.939 | 0.143 | 0.077 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.367 | 1.564 | 1.306 | 0.281 |
| PyTorch matmul | 0.071 | 9.625 | 0.000 | 0.012 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.944 | 3.186 | 0.005 | 0.513 |
| PyTorch eager | 0.396 | 52.994 | 0.001 | 0.029 |
| torch.compile | 0.382 | 3.554 | 1.463 | 3.085 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.750 | 338.998 | 6.501 | 12.534 |
| PyTorch eager | 5.160 | 313.879 | 0.006 | 0.326 |
| torch.compile | 2.049 | 68.216 | 4.358 | 6.090 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.408 | 7.521 | 2.679 | 1.065 |
| PyTorch eager | 0.066 | 26.011 | 0.115 | 0.083 |
| torch.compile | 0.114 | 0.318 | 3.591 | 6.093 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.449 | 2.165 | 2.888 | 0.988 |
| xarray with CuPy | 0.572 | — | 0.259 | — |
| xarray with NumPy | — | 3.774 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.246 | 3.074 | 0.604 | 2.108 |
| xarray with CuPy | 0.766 | — | 0.124 | — |
| xarray with NumPy | — | 10.671 | — | 0.019 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.251 | 6.436 | 0.446 | 0.400 |
| CuPy sparse | 0.576 | — | 9.013 | — |
| SciPy sparse | — | 8.422 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.366 | 1.018 | 0.450 | 0.417 |
| CuPy | 1.792 | — | 6.005 | — |
| Parakeet (Arrow batch to result) | 1.754 | 2.155 | 0.003 | 0.002 |
| NumPy | — | 0.679 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 15.749 | 17.219 | 3.341 | 1.169 |
| CuPy | 0.934 | — | 1.125 | — |
| NumPy | — | 3.956 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.015 | 0.846 | 1.702 | 1.332 |
| CuPy | 0.879 | — | 1.839 | — |
| NumPy | — | 12.370 | — | 0.011 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.371 | 0.926 | 0.554 | 0.675 |
| CuPy | 0.507 | — | 1.083 | — |
| NumPy | — | 0.939 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.194 | 1.067 | 1.424 | 0.537 |
| CuPy | 0.308 | — | 0.277 | — |
| NumPy | — | 0.666 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 1.428 | 0.757 | 0.895 |
| CuPy | 0.868 | — | 0.097 | — |
| NumPy | — | 1.627 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.197 | 0.313 | 0.862 | 0.320 |
| CuPy | 0.135 | — | 0.304 | — |
| NumPy | — | 0.494 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.273 | 0.212 | 0.211 | 0.213 |
| RDKit bulk (CPU) | 0.028 | 0.031 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.825 | 10.723 | 0.009 | 0.011 |
| RDKit parse and bulk (CPU) | 5.156 | 5.897 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.18/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 1.400 | 0.562 | 0.790 |
| JAX ragged_dot | 0.353 | 6.432 | 3.245 | 0.179 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.181 | 0.376 | 0.225 | 0.270 |
| CuPy | 0.435 | — | 0.653 | — |
| NumPy | — | 2.025 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.179 | 0.194 | 0.207 | 0.218 |
| CuPy | 0.268 | — | 0.176 | — |
| NumPy | — | 1.053 | — | 0.001 |

<!-- end measurements -->
