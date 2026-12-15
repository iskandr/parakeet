# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.28 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.28) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.687 | 412.980 | 1.151 | 1.286 |
| Parakeet (comprehension) | 29.623 | 412.908 | 0.335 | 0.782 |
| Parakeet (par.* combinators) | 31.558 | 349.637 | 0.798 | 0.727 |
| Parakeet (par.map) | 29.695 | 414.484 | 0.307 | 0.770 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.383 | — | 0.243 | — |
| torch.compile | 17.908 | — | 6.230 | — |
| torch.compile (broadcast) | 75.528 | — | 7.106 | — |
| JAX jit | 130.636 | — | 0.366 | — |
| JAX jit (blocked GEMM) | 27.010 | 694.683 | 2.298 | 1.317 |
| Faiss (IndexFlatL2) | 16.393 | 813.626 | 0.102 | 0.831 |
| PyKeOps | 42.992 | 1,192.713 | 0.175 | 7.343 |
| Numba (parallel) | — | 1,595.582 | — | 2.796 |
| SciPy (cKDTree) | — | 2,653.657 | — | 2.898 |
| scikit-learn (brute) | — | 10,025.648 | — | 10.131 |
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
| Parakeet (NumPy style) · untiled | 8.862 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.479 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.857 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.527 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.185 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.546 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.201 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.568 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.448 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.812 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.420 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.763 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.563 | 2,397.570 | 1.925 | 2.815 |
| Parakeet (par.nn helpers) | 68.831 | 2,423.219 | 0.384 | 2.692 |
| Parakeet (comprehension) | 68.829 | 2,401.496 | 1.044 | 2.743 |
| Parakeet (par.* combinators) | 68.461 | 2,401.606 | 0.369 | 2.653 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.978 | — | 0.091 | — |
| torch.compile | 34.964 | — | 4.082 | — |
| torch.compile (broadcast) | 92.871 | — | 3.358 | — |
| JAX jit | 148.633 | — | 5.789 | — |
| JAX jit (blocked GEMM) | 48.962 | 4,246.214 | 1.421 | 5.107 |
| PyKeOps | 47.098 | 2,363.454 | 0.144 | 8.521 |
| Numba (parallel) | — | 2,371.263 | — | 4.414 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.042 | 492.823 | 2.794 | 1.214 |
| Parakeet (par.nn helpers) | 19.986 | 462.482 | 0.274 | 1.196 |
| Parakeet (par.* combinators) | 14.704 | 481.730 | 2.666 | 1.296 |
| CuPy | 123.113 | — | 5.454 | — |
| PyTorch SDPA | 13.014 | 104,980.267 | 0.200 | 103.366 |
| torch.compile | 13.178 | — | 0.123 | — |
| JAX jit | 22.403 | — | 3.083 | — |
| JAX jit (causal SDPA) | 22.486 | 1,926.211 | 0.600 | 1.987 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.388 | 18.095 | 0.453 | 0.319 |
| Parakeet (comprehension) | 13.393 | 20.956 | 0.387 | 0.322 |
| Parakeet (NumPy broadcast) | 13.385 | 21.406 | 0.296 | 0.312 |
| Parakeet (for loop) | 13.391 | 22.299 | 0.338 | 0.312 |
| CuPy | 26.460 | — | 0.956 | — |
| PyTorch (scatter_add) | 26.333 | 74.020 | 0.074 | 0.118 |
| torch.compile | 13.225 | — | 1.111 | — |
| JAX jit | 13.144 | — | 0.159 | — |
| JAX jit (segment sum) | 25.316 | 67.745 | 0.149 | 0.152 |
| Numba (parallel) | — | 9.217 | — | 2.817 |
| Numba (serial) | — | 43.385 | — | 0.401 |
| NumPy | — | 134.849 | — | 0.134 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 112.271 | Not run on this backend | 1.489 | — |
| Parakeet (BFS->DFS, CUDA) | 120.211 | Not run on this backend | 1.275 | — |
| XGBoost (CUDA hist, 1 tree) | 8.317 | — | 0.083 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 28.792 | — | 0.931 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.476 | — | 1.045 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 22.953 | — | 0.884 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 11.448 | — | 1.211 |
| scikit-learn (HistGB) | — | 52.746 | — | 0.096 |
| LightGBM (1 tree) | — | 3.763 | — | 0.033 |
| XGBoost (hist, 1 tree) | — | 2.655 | — | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 69.705 | Not run on this backend | 0.074 | — |
| Parakeet (BFS->DFS, CUDA) | 75.404 | Not run on this backend | 0.077 | — |
| XGBoost (CUDA hist, 1 tree) | 7.663 | — | 0.011 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.018 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.801 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.629 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.702 | — | 0.006 |
| scikit-learn (HistGB) | — | 37.941 | — | 0.053 |
| LightGBM (1 tree) | — | 4.741 | — | 0.023 |
| XGBoost (hist, 1 tree) | — | 2.708 | — | 0.060 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.821 | 2,591.901 | 2.422 | 2.800 |
| Parakeet (par.nn helpers) | 38.126 | 2,555.377 | 0.261 | 2.799 |
| Parakeet (par.* combinators) | 37.498 | 2,606.978 | 0.616 | 2.936 |
| CuPy | 74.965 | — | 0.663 | — |
| PyTorch (cross_entropy) | 19.706 | 803.136 | 0.051 | 0.962 |
| torch.compile | 12.537 | — | 2.044 | — |
| JAX jit | 15.162 | — | 4.358 | — |
| JAX jit (blocked logsumexp) | 21.673 | 1,816.496 | 0.810 | 1.926 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.713 | 24.256 | 0.519 | 0.151 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.592 | 32.894 | 7.917 | 9.164 | 4.9e-08 | 1e-07 | 133 |
| Parakeet par.nn.Module FP32 | 2.336 | 30.675 | 5.036 | 7.286 | 4.4e-08 | 1.1e-07 | 110 |
| Parakeet NumPy functional TF32 | 2.558 | Not run on this backend | 10.245 | — | 7.5e-05 | — | 123 |
| Parakeet par.nn.Module TF32 | 2.308 | Not run on this backend | 6.996 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 3.106 | 58.289 | 12.420 | 25.226 | 4.3e-08 | 1e-07 | — |
| torch.compile TF32 | 3.127 | — | 5.173 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 3.124 | — | 8.169 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.542 | 27.409 | 17.424 | 1.204 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.006 | — | 5.619 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.450 | 186.517 | 0.037 | 0.460 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.210 | 377.637 | 7.928 | 12.219 | 1.6e-07 | 2.1e-07 | 209 |
| Parakeet par.nn.Module FP32 | 13.929 | 323.635 | 6.403 | 10.577 | 1.6e-07 | 2.1e-07 | 191 |
| Parakeet NumPy functional TF32 | 6.962 | Not run on this backend | 9.100 | — | 7.9e-05 | — | 221 |
| Parakeet par.nn.Module TF32 | 6.184 | Not run on this backend | 7.201 | — | 7.9e-05 | — | 203 |
| torch.compile FP32 | 8.304 | 192.247 | 10.589 | 11.663 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.049 | — | 8.446 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.261 | — | 8.866 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.009 | 249.973 | 27.606 | 1.160 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.830 | — | 7.331 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.815 | 855.008 | 0.069 | 1.227 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 54.269 | 1,597.502 | 8.248 | 17.222 | 1.7e-07 | 1.2e-07 | 291 |
| Parakeet par.nn.Module FP32 | 53.084 | 1,474.803 | 7.892 | 18.267 | 1.8e-07 | 1.3e-07 | 266 |
| Parakeet NumPy functional TF32 | 20.155 | Not run on this backend | 8.456 | — | 8.1e-05 (4 outlier leaves) | — | 309 |
| Parakeet par.nn.Module TF32 | 22.597 | Not run on this backend | 7.515 | — | 8.2e-05 (5 outlier leaves) | — | 284 |
| torch.compile FP32 | 44.345 | 654.349 | 14.623 | 17.527 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.051 | — | 11.650 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.671 | — | 10.146 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.790 | 975.183 | 28.922 | 2.231 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.376 | — | 8.417 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.28/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.010 | 0.587 |
| Parakeet TF32 PTX | 6.944 | 15.723 |
| Parakeet TF32 NVRTC | 6.727 | 13.151 |
| Parakeet TF32 nvcc | 6.166 | 12.580 |
| torch.compile FP32 | 9.974 | 1.878 |
| torch.compile TF32 | 5.091 | 0.703 |
| torch.compile SDPA TF32 | 5.260 | 0.645 |
| JAX jit FP32 | 12.201 | 28.877 |
| JAX jit TF32 | 5.700 | 7.297 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.275 | 2,117.221 | 0.573 | 3.860 |
| Parakeet (2D comprehension) | 24.348 | 2,045.513 | 0.310 | 2.266 |
| PyTorch (CUDA eager) | 301.751 | — | 0.370 | — |
| PyTorch (CUDA torch.compile) | 16.285 | — | 99.331 | — |
| JAX (CUDA jit) | 29.718 | — | 5.941 | — |
| Numba (parallel) | — | 1,037.400 | — | 1.847 |
| PyTorch (shifted stencil) | — | 17,027.946 | — | 16.782 |
| JAX (jit shifted stencil) | — | 2,197.451 | — | 3.161 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 27.553 | 1,246.394 | 2.394 | 2.138 |
| Parakeet (online parfor, O(N) mem) | 848.837 | 1,760.015 | 1.325 | 2.455 |
| PyTorch (CUDA eager) | 46.392 | — | 0.282 | — |
| PyTorch (CUDA torch.compile) | 16.094 | — | 25.689 | — |
| JAX (CUDA jit) | 12.295 | — | 3.299 | — |
| SciPy (cdist + logsumexp) | — | 21,703.413 | — | 21.810 |
| Numba (parallel online) | — | 1,040.103 | — | 3.005 |
| PyTorch (cdist + logsumexp) | — | 2,737.258 | — | 2.800 |
| JAX (jit + logsumexp) | — | 1,813.411 | — | 1.556 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.877 | 626.818 | 0.267 | 0.816 |
| Parakeet (NumPy vectorized) | 12.248 | 649.827 | 0.556 | 1.084 |
| PyTorch (CUDA eager) | 871.214 | — | 0.871 | — |
| JAX (CUDA jit) | 34.622 | — | 0.168 | — |
| NumPy (vectorized RK4) | — | 32,255.277 | — | 26.942 |
| Numba (parallel) | — | 610.166 | — | 1.340 |
| PyTorch (vectorized RK4) | — | 10,193.014 | — | 8.879 |
| JAX (jit + fori_loop) | — | 4,843.876 | — | 5.047 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 815.146 | 918.570 | 1.424 | 1.343 |
| Parakeet (par.value_and_grad) | 67.592 | 2,994.045 | 0.786 | 3.521 |
| Parakeet (closed-form grad) | 67.709 | 2,985.026 | 0.677 | 3.210 |
| PyTorch (CUDA autograd) | 35.097 | — | 0.157 | — |
| JAX (CUDA jit + value_and_grad) | 31.344 | — | 0.495 | — |
| NumPy (vectorized GD) | — | 2,381.025 | — | 2.474 |
| Numba (parallel) | — | 123.649 | — | 1.458 |
| PyTorch (autograd GD) | — | 8,267.731 | — | 7.971 |
| JAX (jit + value_and_grad) | — | 5,414.730 | — | 5.234 |
| scikit-learn (L-BFGS solver) | — | 628.021 | — | 0.621 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.311 | 22.774 | 0.323 | 0.724 |
| JAX (sorted segment sum) | 6.690 | — | 0.204 | — |
| Parakeet (comprehension) | Not run on this backend | 19.780 | — | 0.335 |
| Parakeet (loop, 1T) | Not run on this backend | 17.891 | — | 0.313 |
| SciPy (scipy.sparse CSR) | — | 54.343 | — | 0.056 |
| Numba (parallel) | — | 18.431 | — | 1.024 |
| PyTorch (sparse CSR mm) | — | 22.540 | — | 0.047 |
| JAX (jit segment_sum) | — | 160.420 | — | 0.422 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.209 | 1.552 | 0.368 | 0.284 |
| JAX (batched anti-diagonals) | 4.339 | — | 0.151 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.319 | — | 0.264 |
| Numba (parallel) | — | 0.901 | — | 1.059 |
| NumPy (anti-diagonal batched) | — | 1,017.609 | — | 1.018 |
| PyTorch (anti-diagonal batched) | — | 162.581 | — | 0.179 |
| JAX (vmap + lax.scan) | — | 59.159 | — | 0.402 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.125 | 2.437 | 0.382 | 0.280 |
| JAX (jit + lax.scan) | 2.975 | 34.315 | 0.127 | 0.228 |
| NumPy (batched vectorized) | — | 382.201 | — | 0.386 |
| Numba (parallel) | — | 1.454 | — | 1.586 |
| PyTorch (batched vectorized) | — | 58.666 | — | 0.090 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.293 | 3.581 | 0.484 | 2.082 |
| Parakeet (par.map) | 0.345 | Not run on this backend | 0.264 | — |
| Parakeet (comprehension) | 0.283 | 3.864 | 0.252 | 0.198 |
| PyTorch (torch.compile) | 0.142 | — | 2.905 | — |
| PyTorch (eager) | 0.662 | — | 0.057 | — |
| JAX (jit) | 0.368 | — | 0.176 | — |
| Parakeet (par operators) | Not run on this backend | 3.601 | — | 0.205 |
| Parakeet (loop, 1T) | Not run on this backend | 3.662 | — | 0.197 |
| NumPy (broadcast) | — | 111.137 | — | 0.136 |
| Numba (parallel) | — | 2.382 | — | 0.944 |
| Numba (1T) | — | 88.164 | — | 0.332 |
| PyTorch (CPU) | — | 1,127.630 | — | 1.286 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.186 | Not run on this backend | 0.226 | — |
| Parakeet (comprehension) | 0.183 | 3.550 | 0.264 | 0.193 |
| JAX (jit) | 4.193 | — | 0.119 | — |
| Parakeet (par operators) | Not run on this backend | 3.573 | — | 0.197 |
| Parakeet (loop, 1T) | Not run on this backend | 89.236 | — | 0.255 |
| NumPy (vectorized) | — | 1,001.431 | — | 0.760 |
| Numba (parallel) | — | 6.216 | — | 0.602 |
| Numba (1T) | — | 84.172 | — | 0.278 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.405 | Not run on this backend | 0.453 | — |
| Parakeet (NumPy) | 0.420 | 1.078 | 0.445 | 0.228 |
| Parakeet (comprehension) | 0.406 | 1.149 | 0.452 | 0.236 |
| PyTorch (torch.compile) | 0.495 | — | 1.258 | — |
| JAX (jit) | 0.490 | — | 1.561 | — |
| Parakeet (par operators) | Not run on this backend | 1.085 | — | 0.227 |
| Parakeet (loop, 1T) | Not run on this backend | 18.685 | — | 0.297 |
| NumPy (broadcast) | — | 980.059 | — | 0.966 |
| Numba (parallel) | — | 1.850 | — | 0.513 |
| PyTorch (broadcast) | — | 335.380 | — | 0.335 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.507 | 11.431 | 0.378 | 0.361 |
| Parakeet (par.parfor) | 0.505 | Not run on this backend | 0.297 | — |
| Parakeet (comprehension) | 0.698 | 22.832 | 0.411 | 0.357 |
| PyTorch (torch.compile) | 0.293 | — | 4.327 | — |
| JAX (jit) | 2.107 | — | 0.080 | — |
| Parakeet (par operators) | Not run on this backend | 14.443 | — | 0.295 |
| Parakeet (loop, 1T) | Not run on this backend | 16.399 | — | 0.275 |
| NumPy (slicing) | — | 23.017 | — | 0.027 |
| Numba (parallel) | — | 2.366 | — | 0.500 |
| PyTorch (conv2d) | — | 48.001 | — | 0.078 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.269 | Not run on this backend | 0.455 | — |
| JAX (associative_scan) | 0.836 | — | 1.538 | — |
| Parakeet (parallel scan) | Not run on this backend | 15.988 | — | 0.348 |
| Parakeet (SciPy lfilter) | Not run on this backend | 16.233 | — | 0.229 |
| Parakeet (1T) | Not run on this backend | 32.092 | — | 0.201 |
| SciPy (lfilter) | — | 64.591 | — | 0.065 |
| Numba (1T) | — | 24.862 | — | 0.150 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.472 | 12.356 | 0.851 | 0.504 |
| Parakeet (comprehension) | 1.506 | 12.725 | 0.728 | 0.508 |
| PyTorch (torch.compile) | 0.452 | — | 2.107 | — |
| JAX (jit) | 0.871 | — | 0.466 | — |
| Parakeet (loop, 1T) | Not run on this backend | 88.965 | — | 0.399 |
| NumPy (matmul + add.at) | — | 129.514 | — | 0.129 |
| Numba (parallel) | — | 9.559 | — | 3.100 |
| PyTorch (cdist + scatter) | — | 266.115 | — | 0.237 |
| scikit-learn (KMeans, 1 iter) | — | 54.536 | — | 0.109 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.28/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.399 | Not run on this backend | 0.512 | — |
| Parakeet (Biotite sequences to score) | 14.877 | 3.960 | 0.736 | 0.520 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.884 | — | 0.334 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.342 | — | 0.533 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.830 | — | 0.572 |
| Biopython (C PairwiseAligner) | — | 15.881 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 23.605 | — | 0.026 |
| parasail (C SIMD) | — | 12.563 | — | 0.013 |
| Numba (parallel) | — | 0.389 | — | 1.268 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.915 | Not run on this backend | 0.805 | — |
| Parakeet (list[str] to result) | 4.290 | 1.615 | 0.593 | 0.319 |
| Parakeet (pandas Arrow strings to result) | 4.178 | 1.147 | 0.351 | 0.324 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.623 | — | 0.705 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.734 | — | 0.270 |
| Parakeet (naive DP, multicore) | Not run on this backend | 4.080 | — | 0.244 |
| edlib (C++ Myers) | — | 7.167 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.942 | — | 0.005 |
| Numba (parallel) | — | 0.141 | — | 2.315 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.323 | Not run on this backend | 1.535 | — |
| PyTorch (torch.compile float32) | 0.765 | — | 2.588 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 19.069 | — | 2.205 |
| Parakeet (tiled, 1T) | Not run on this backend | 56.122 | — | 0.448 |
| Parakeet (naive loop, 1T) | Not run on this backend | 58.319 | — | 0.231 |
| RDKit (C++ BulkTanimoto) | — | 305.546 | — | 0.302 |
| Numba (parallel) | — | 1.734 | — | 0.790 |
| SciPy (cdist jaccard) | — | 7,705.750 | — | 7.767 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.846 | Not run on this backend | 4.261 | — |
| Parakeet (comprehension) | 0.999 | Not run on this backend | 4.411 | — |
| Parakeet (Biotite atoms to result) | 1.707 | Not run on this backend | 4.168 | — |
| PyTorch (batched SVD) | 1.813 | 7.095 | 0.757 | 0.038 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.099 | — | 2.958 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.919 | — | 2.632 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.283 | — | 2.198 |
| NumPy (batched SVD) | — | 26.475 | — | 0.027 |
| Biotite (batched f32) | — | 26.264 | — | 0.030 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.797 | — | 2.767 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.407 | Not run on this backend | 0.288 | — |
| PyTorch (scatter_add) | 0.870 | — | 0.029 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 23.509 | — | 0.319 |
| Parakeet (scatter, 1T) | Not run on this backend | 23.665 | — | 0.227 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.684 | — | 0.217 |
| NumPy (6× bincount) | — | 34.614 | — | 0.040 |
| Numba (1T) | — | 7.547 | — | 0.254 |
| Numba (parallel) | — | 69.149 | — | 3.219 |
| PyTorch (scatter) | — | 26.946 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.186 | 1.834 | 0.606 | 0.602 |
| Parakeet (par.parfor) | 0.184 | 1.131 | 0.363 | 0.278 |
| Parakeet (NumPy) | 0.374 | 5.470 | 1.438 | 1.264 |
| Parakeet (Biotite atoms to result) | 1.524 | Not run on this backend | 5.816 | — |
| PyTorch (torch.compile) | 0.102 | — | 1.760 | — |
| JAX (jit) | 0.284 | — | 0.393 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.139 | — | 0.267 |
| NumPy (broadcast) | — | 33.618 | — | 0.043 |
| Biotite (dihedral) | — | 42.322 | — | 0.043 |
| Numba (parallel) | — | 0.384 | — | 0.934 |
| PyTorch (vectorized) | — | 11.827 | — | 0.015 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 6.818 | — | 4.442 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.707 | Not run on this backend | 0.422 | — |
| Parakeet (filter_pairs) | 3.195 | Not run on this backend | 0.495 | — |
| Parakeet (Biotite atoms to result) | 5.283 | 3.549 | 0.380 | 0.328 |
| PyTorch (cdist + nonzero) | 0.893 | — | 0.036 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.425 | — | 0.845 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.877 | — | 0.283 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.743 | — | 0.277 |
| Parakeet (loop, 1T) | Not run on this backend | 18.385 | — | 0.271 |
| SciPy (cKDTree.query_pairs) | — | 6.002 | — | 0.006 |
| Biotite (CellList) | — | 8.076 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 1.431 | — | 1.299 |
| SciPy (cdist full matrix) | — | 106.760 | — | 0.109 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 89.620 | 176.095 | 0.639 | 0.600 |
| Parakeet (FASTQ text pairs to result) | 144.999 | 157.456 | 0.673 | 0.607 |
| Parakeet (read comprehension) | Not run on this backend | 194.896 | — | 0.693 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 548.019 | — | 0.971 |
| Numba (parallel rolling) | — | 519.467 | — | 4.092 |
| Biotite (KmerAlphabet) | — | 6,702.205 | — | 9.630 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.765 | Not run on this backend | 0.902 | — |
| Parakeet (list[str] to result) | 7.145 | 3.012 | 0.265 | 0.196 |
| Parakeet (packed, multicore) | Not run on this backend | 0.971 | — | 0.616 |
| Parakeet (packed, 1T) | Not run on this backend | 9.447 | — | 0.521 |
| Numba (same unitig scoring, parallel) | — | 0.282 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 14.227 | Not run on this backend | 0.855 | — |
| Parakeet (list[str] to abundance) | 55.252 | 59.414 | 1.310 | 1.096 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.165 | — | 0.746 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 124.001 | — | 0.712 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 72.584 | — | 0.642 |
| Numba (parallel EC + EM) | — | 11.279 | — | 4.571 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.021 | 3.785 | 2.197 | 1.082 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.221 | — | 1.856 |
| Parakeet (1T) | Not run on this backend | 24.871 | — | 0.031 |
| Numba (parallel, 32T) | — | 11.818 | — | 13.029 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,049.061 | — | 2.073 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.369 | 1.558 | 0.825 | 0.691 |
| Parakeet (pandas, dense keys) | 1.387 | 2.582 | 0.518 | 1.038 |
| Parakeet (SeriesGroupBy .agg) | 1.371 | 2.562 | 0.350 | 0.580 |
| Parakeet (pandas, dynamic keys) | 9.724 | 16.253 | 0.978 | 1.093 |
| Parakeet (direct pd.DataFrame) | 10.225 | 25.577 | 0.642 | 1.075 |
| pandas (eager) | — | 24.672 | — | 0.035 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 44.979 | 73.890 | 1.019 | 1.448 |
| Parakeet (direct pd.DataFrame) | 47.848 | 75.956 | 0.897 | 1.450 |
| pandas (eager) | — | 42.950 | — | 0.044 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 17.430 | 21.703 | 0.770 | 1.276 |
| Parakeet (direct pd.DataFrame) | 19.571 | 23.076 | 0.541 | 0.840 |
| pandas (eager) | — | 7.992 | — | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.021 | 1.625 | 0.368 | 0.383 |
| Parakeet (direct pd.DataFrame) | 1.689 | 2.578 | 0.236 | 0.293 |
| pandas (eager) | — | 4.858 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.612 | 1.944 | 0.611 | 0.899 |
| Parakeet (direct pd.Series) | 6.497 | 2.413 | 0.430 | 0.588 |
| pandas (eager) | — | 21.019 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.239 | 5.567 | 0.553 | 0.549 |
| Parakeet (direct pd.Series) | 11.294 | 5.524 | 0.384 | 0.372 |
| pandas (eager) | — | 40.942 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.034 | 1.664 | 0.341 | 0.469 |
| Parakeet (direct pd.Series Arrow) | 1.237 | 2.078 | 0.223 | 0.284 |
| pandas (eager, object str) | — | 17.882 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 18.153 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.997 | 8.965 | 0.431 | 0.646 |
| Parakeet (direct pd.Series Float64) | 9.704 | 11.432 | 0.454 | 0.399 |
| pandas (eager) | — | 27.049 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.038 | 1.778 | 0.291 | 0.312 |
| Parakeet (direct pd.DataFrame) | 1.741 | 2.402 | 0.214 | 0.268 |
| pandas (eager) | — | 24.589 | — | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.942 | 0.301 | 0.215 | 0.230 |
| Python class + NumPy (eager) | — | 1.335 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.604 | 2.216 | 0.186 | 0.182 |
| Parakeet (Alphabet LUT) | 1.613 | 0.888 | 0.183 | 0.179 |
| Parakeet (loop) | 1.118 | Not run on this backend | 0.192 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.422 | — | 0.217 |
| NumPy (broadcast) | — | 10.895 | — | 0.012 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 16.428 | 1.357 | 1.103 | 1.365 |
| pandas (eager) | — | 0.403 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.004 | 0.714 | 0.268 | 0.262 |
| pandas (eager) | — | 0.944 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.549 | 1.575 | 0.281 | 0.322 |
| pandas (eager) | — | 4.287 | — | 0.009 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.914 | 1.819 | 0.314 | 0.432 |
| pandas (eager) | — | 5.686 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.361 | 0.765 |
| Parakeet (comprehension) | 0.345 | 0.375 |
| Parakeet (par.* combinators) | 0.389 | 0.383 |
| Parakeet (par.map) | 0.389 | 0.373 |
| Parakeet (for loop) | 0.332 | 0.381 |
| Numba (parallel) | 0.052 | 1.072 |
| Faiss (IndexFlatL2) | 0.082 | 0.006 |
| SciPy (cKDTree) | 8.743 | 0.010 |
| scikit-learn (brute) | 1.132 | 0.021 |
| PyKeOps | 0.089 | 6.155 |
| PyTorch (cdist) | 217.524 | 0.263 |
| NumPy | 9.323 | 0.019 |
| JAX jit (blocked GEMM) | 0.559 | 0.225 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.114 | 0.397 |
| Parakeet (par.nn helpers) | 1.107 | 0.278 |
| Parakeet (comprehension) | 1.044 | 0.308 |
| Parakeet (par.* combinators) | 1.095 | 0.272 |
| Parakeet (for loop) | 0.959 | 0.292 |
| Numba (parallel) | 0.118 | 1.795 |
| PyKeOps | 0.196 | 5.973 |
| SciPy (cdist) | 1.472 | 0.009 |
| PyTorch (cdist) | 223.932 | 0.254 |
| NumPy | 9.801 | 0.011 |
| JAX jit (blocked GEMM) | 1.133 | 0.103 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.366 | 0.003 |
| Parakeet (comprehension) | 1.329 | 0.002 |
| Parakeet (par.* combinators) | 1.151 | 0.002 |
| Parakeet (par.map) | 1.281 | 0.002 |
| Parakeet (for loop) | 1.138 | 0.002 |
| Numba (parallel) | 2.807 | 0.004 |
| Faiss (IndexFlatL2) | 1.098 | 0.013 |
| SciPy (cKDTree) | 13.732 | 0.015 |
| scikit-learn (brute) | 18.080 | 0.019 |
| PyKeOps | 2.160 | 0.005 |
| PyTorch (cdist) | 218.394 | 0.214 |
| NumPy | 248.632 | 0.261 |
| JAX jit (blocked GEMM) | 4.774 | 0.097 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.004 | 0.006 |
| Parakeet (par.nn helpers) | 4.993 | 0.006 |
| Parakeet (comprehension) | 4.984 | 0.008 |
| Parakeet (par.* combinators) | 4.810 | 0.006 |
| Parakeet (for loop) | 4.005 | 0.005 |
| Numba (parallel) | 4.039 | 0.006 |
| PyKeOps | 4.287 | 0.023 |
| SciPy (cdist) | 85.386 | 0.089 |
| PyTorch (cdist) | 241.783 | 0.266 |
| NumPy | 277.105 | 0.285 |
| JAX jit (blocked GEMM) | 11.026 | 0.157 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.499 | 0.717 |
| Parakeet (par.nn helpers) | 1.481 | 0.694 |
| Parakeet (par.* combinators) | 1.429 | 0.827 |
| PyTorch SDPA | 584.452 | 0.569 |
| NumPy | 6.737 | 0.025 |
| JAX jit (causal SDPA) | 2.924 | 0.158 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.609 | 0.380 |
| Parakeet (par.nn helpers) | 1.525 | 0.357 |
| Parakeet (par.* combinators) | 1.422 | 0.487 |
| PyTorch (cross_entropy) | 0.550 | 0.022 |
| NumPy | 3.947 | 0.005 |
| JAX jit (blocked logsumexp) | 3.433 | 0.166 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.505 | 0.323 |
| Parakeet (comprehension) | 0.478 | 0.313 |
| Parakeet (NumPy broadcast) | 0.558 | 0.307 |
| Parakeet (for loop) | 0.449 | 0.308 |
| Numba (parallel) | 17.997 | 3.279 |
| Numba (serial) | 0.261 | 0.375 |
| PyTorch (scatter_add) | 0.452 | 0.006 |
| NumPy | 0.703 | 0.001 |
| JAX jit (segment sum) | 0.836 | 0.105 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.28 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`2defce32761f`](https://github.com/iskandr/parakeet/commit/2defce32761fa8e71f62d672a70ee4f00aa4d5b5).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.28/benchmarks)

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
| Parakeet (planned) | 0.165 | 0.593 | 0.767 | 0.550 |
| Parakeet (source order) | 0.160 | 0.633 | 0.302 | 0.172 |
| JAX jit (factored) | 0.230 | 0.604 | 0.187 | 0.120 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.427 | 0.514 | 0.190 |
| Parakeet (source order) | 0.841 | 0.337 | 0.395 | 0.171 |
| JAX jit (factored) | 0.176 | 0.187 | 0.178 | 0.076 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.111 | 0.325 | 0.512 | 0.207 |
| Parakeet (source order) | 0.915 | 0.824 | 0.426 | 0.189 |
| JAX jit (factored) | 0.217 | 0.451 | 0.138 | 0.065 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.226 | 0.957 | 1.012 | 0.196 |
| Parakeet (separate projections) | 0.224 | 1.024 | 1.456 | 0.191 |
| JAX jit (factored) | 0.329 | 3.638 | 3.797 | 0.062 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.114 | Not run on this backend | 0.219 | — |
| Parakeet (NVRTC) | 0.115 | Not run on this backend | 0.089 | — |
| JAX jit | 0.213 | 0.551 | 0.080 | 0.016 |
| Parakeet (CPU) | Not run on this backend | 0.420 | — | 0.318 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.349 | 2.698 | 0.822 | 0.773 |
| JAX jit (sorted segment reductions) | 0.532 | 5.083 | 0.378 | 0.419 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.401 | 1.852 | 0.356 | 0.286 |
| JAX jit (rolling hyperplane JVP) | 3.310 | 7.222 | 0.177 | 0.301 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.491 | 1.644 | 0.605 | 0.641 |
| JAX jit (rolling hyperplanes) | 3.315 | 3.562 | 0.235 | 0.309 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.724 | 1.343 | 0.488 | 0.568 |
| Parakeet (Arrow input) | 3.757 | 7.678 | 0.282 | 0.210 |
| pandas Categorical | — | 0.046 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.108 | 1.962 | 0.205 | 0.167 |
| JAX jit (static dictionary) | 0.269 | 0.282 | 0.092 | 0.097 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.191 | 0.707 | 0.429 | 0.545 |
| JAX jit (packed gather) | 0.339 | 0.770 | 0.113 | 0.106 |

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
| Parakeet | 0.360 | 2.535 | 2.042 | 0.252 |
| PyTorch matmul | 0.046 | 73.427 | 0.192 | 0.073 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.361 | 2.098 | 1.294 | 0.254 |
| PyTorch matmul | 0.069 | 7.220 | 0.002 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.362 | 1.070 | 2.065 | 0.234 |
| PyTorch matmul | 0.033 | 79.583 | 0.150 | 0.077 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.361 | 1.114 | 1.325 | 0.242 |
| PyTorch matmul | 0.070 | 8.686 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.122 | 2.442 | 0.005 | 0.448 |
| PyTorch eager | 0.410 | 11.160 | 0.002 | 0.004 |
| torch.compile | 0.400 | 0.455 | 1.512 | 2.190 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.968 | 181.244 | 6.436 | 10.571 |
| PyTorch eager | 5.377 | 45.313 | 0.007 | 0.204 |
| torch.compile | 2.171 | 29.973 | 4.402 | 4.969 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.410 | 1.156 | 2.653 | 0.866 |
| PyTorch eager | 0.071 | 23.988 | 0.093 | 0.062 |
| torch.compile | 0.116 | 0.235 | 3.630 | 5.594 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.449 | 2.184 | 2.839 | 0.836 |
| xarray with CuPy | 0.557 | — | 0.244 | — |
| xarray with NumPy | — | 3.486 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.395 | 2.139 | 0.618 | 1.802 |
| xarray with CuPy | 0.753 | — | 0.121 | — |
| xarray with NumPy | — | 9.442 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.246 | 2.730 | 0.409 | 0.343 |
| CuPy sparse | 0.574 | — | 8.626 | — |
| SciPy sparse | — | 7.453 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.373 | 1.487 | 0.445 | 0.370 |
| CuPy | 1.796 | — | 6.045 | — |
| Parakeet (Arrow batch to result) | 1.759 | 2.487 | 0.004 | 0.002 |
| NumPy | — | 0.532 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 14.841 | 16.207 | 3.283 | 0.989 |
| CuPy | 0.950 | — | 1.113 | — |
| NumPy | — | 3.814 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.135 | 0.734 | 1.667 | 1.087 |
| CuPy | 0.899 | — | 1.872 | — |
| NumPy | — | 9.242 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.376 | 0.988 | 0.603 | 0.596 |
| CuPy | 0.509 | — | 1.123 | — |
| NumPy | — | 0.743 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.189 | 0.879 | 1.441 | 0.496 |
| CuPy | 0.312 | — | 0.276 | — |
| NumPy | — | 0.482 | — | 0.002 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 1.598 | 0.769 | 0.842 |
| CuPy | 0.868 | — | 0.099 | — |
| NumPy | — | 1.374 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.200 | 0.649 | 0.899 | 0.291 |
| CuPy | 0.132 | — | 0.272 | — |
| NumPy | — | 0.406 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.270 | 0.127 | 0.212 | 0.180 |
| RDKit bulk (CPU) | 0.026 | 0.026 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.911 | 9.875 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.237 | 5.627 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.28/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.205 | 0.862 | 0.572 | 0.623 |
| JAX ragged_dot | 0.337 | 5.077 | 3.163 | 0.160 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.188 | 0.419 | 0.234 | 0.224 |
| CuPy | 0.426 | — | 0.651 | — |
| NumPy | — | 1.624 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.178 | 0.385 | 0.202 | 0.181 |
| CuPy | 0.265 | — | 0.181 | — |
| NumPy | — | 0.982 | — | 0.002 |

<!-- end measurements -->
