# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.27 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.27) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.835 | 432.851 | 1.135 | 1.307 |
| Parakeet (comprehension) | 29.692 | 431.529 | 0.314 | 0.823 |
| Parakeet (par.* combinators) | 31.513 | 377.084 | 0.820 | 0.766 |
| Parakeet (par.map) | 29.614 | 428.546 | 0.305 | 0.860 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.525 | — | 0.232 | — |
| torch.compile | 18.089 | — | 6.025 | — |
| torch.compile (broadcast) | 75.759 | — | 6.856 | — |
| JAX jit | 130.393 | — | 0.369 | — |
| JAX jit (blocked GEMM) | 24.544 | 726.313 | 2.440 | 0.878 |
| Faiss (IndexFlatL2) | 18.222 | 1,166.965 | 0.095 | 1.276 |
| PyKeOps | 42.895 | 1,305.246 | 0.170 | 8.143 |
| Numba (parallel) | — | 1,690.259 | — | 2.882 |
| SciPy (cKDTree) | — | 2,936.278 | — | 3.155 |
| scikit-learn (brute) | — | 10,820.244 | — | 10.449 |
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
| Parakeet (NumPy style) · untiled | 8.415 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.492 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.447 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.536 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.325 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.660 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.539 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.684 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.761 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.877 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.073 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.875 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.604 | 2,501.528 | 2.059 | 2.977 |
| Parakeet (par.nn helpers) | 68.645 | 2,418.191 | 0.375 | 2.719 |
| Parakeet (comprehension) | 68.718 | 2,437.324 | 1.071 | 2.791 |
| Parakeet (par.* combinators) | 68.475 | 2,399.030 | 0.359 | 2.664 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.849 | — | 0.089 | — |
| torch.compile | 35.056 | — | 3.947 | — |
| torch.compile (broadcast) | 92.720 | — | 3.324 | — |
| JAX jit | 148.871 | — | 7.722 | — |
| JAX jit (blocked GEMM) | 48.849 | 4,025.369 | 1.613 | 6.056 |
| PyKeOps | 46.702 | 2,421.620 | 0.141 | 8.740 |
| Numba (parallel) | — | 2,357.977 | — | 4.533 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.059 | 573.959 | 3.078 | 1.270 |
| Parakeet (par.nn helpers) | 19.979 | 548.674 | 0.280 | 1.238 |
| Parakeet (par.* combinators) | 14.978 | 539.693 | 3.052 | 1.390 |
| CuPy | 123.289 | — | 5.398 | — |
| PyTorch SDPA | 13.130 | 102,691.135 | 0.063 | 109.610 |
| torch.compile | 13.203 | — | 0.115 | — |
| JAX jit | 22.604 | — | 3.339 | — |
| JAX jit (causal SDPA) | 22.612 | 1,827.611 | 0.547 | 1.990 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.695 | 18.623 | 0.458 | 0.325 |
| Parakeet (comprehension) | 13.395 | 24.189 | 0.386 | 0.313 |
| Parakeet (NumPy broadcast) | 13.442 | 25.163 | 0.300 | 0.312 |
| Parakeet (for loop) | 13.432 | 25.109 | 0.331 | 0.308 |
| CuPy | 26.388 | — | 0.964 | — |
| PyTorch (scatter_add) | 26.361 | 63.686 | 0.067 | 0.077 |
| torch.compile | 13.232 | — | 1.009 | — |
| JAX jit | 16.078 | — | 0.174 | — |
| JAX jit (segment sum) | 25.363 | 59.026 | 0.153 | 0.141 |
| Numba (parallel) | — | 8.574 | — | 2.859 |
| Numba (serial) | — | 41.761 | — | 0.393 |
| NumPy | — | 110.882 | — | 0.112 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 114.585 | Not run on this backend | 1.515 | — |
| Parakeet (BFS->DFS, CUDA) | 119.329 | Not run on this backend | 1.256 | — |
| XGBoost (CUDA hist, 1 tree) | 7.030 | — | 0.142 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 22.557 | — | 0.921 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.322 | — | 1.083 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 22.120 | — | 0.927 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 9.992 | — | 1.247 |
| scikit-learn (HistGB) | — | 67.298 | — | 0.103 |
| LightGBM (1 tree) | — | 4.542 | — | 0.035 |
| XGBoost (hist, 1 tree) | — | 2.788 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 68.891 | Not run on this backend | 0.073 | — |
| Parakeet (BFS->DFS, CUDA) | 75.278 | Not run on this backend | 0.081 | — |
| XGBoost (CUDA hist, 1 tree) | 25.514 | — | 0.013 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.015 | — | 0.010 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.797 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.682 | — | 0.009 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.662 | — | 0.005 |
| scikit-learn (HistGB) | — | 53.422 | — | 0.055 |
| LightGBM (1 tree) | — | 6.787 | — | 0.024 |
| XGBoost (hist, 1 tree) | — | 2.866 | — | 0.074 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.694 | 2,586.009 | 2.163 | 2.881 |
| Parakeet (par.nn helpers) | 37.777 | 2,588.098 | 0.274 | 2.799 |
| Parakeet (par.* combinators) | 37.497 | 2,633.008 | 0.604 | 2.972 |
| CuPy | 75.105 | — | 0.661 | — |
| PyTorch (cross_entropy) | 20.120 | 926.831 | 0.022 | 0.918 |
| torch.compile | 12.843 | — | 1.907 | — |
| JAX jit | 16.796 | — | 4.760 | — |
| JAX jit (blocked logsumexp) | 21.829 | 1,573.031 | 0.830 | 1.804 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.117 | 26.895 | 0.702 | 0.201 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.225 | 32.090 | 8.866 | 9.013 | 4.7e-08 | 1e-07 | 125 |
| Parakeet par.nn.Module FP32 | 2.329 | 37.435 | 5.095 | 7.904 | 4.2e-08 | 1.1e-07 | 102 |
| Parakeet NumPy functional TF32 | 2.066 | Not run on this backend | 10.142 | — | 7.5e-05 | — | 115 |
| Parakeet par.nn.Module TF32 | 2.132 | Not run on this backend | 7.384 | — | 7.5e-05 | — | 104 |
| torch.compile FP32 | 3.163 | 54.012 | 14.059 | 24.242 | 5.9e-08 | 1e-07 | — |
| torch.compile TF32 | 3.146 | — | 4.901 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 3.174 | — | 8.268 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.128 | 25.036 | 19.463 | 1.172 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.932 | — | 6.717 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.566 | 227.141 | 0.068 | 0.469 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.081 | 400.819 | 9.199 | 14.994 | 1.6e-07 | 2.1e-07 | 198 |
| Parakeet par.nn.Module FP32 | 12.702 | 339.313 | 6.677 | 13.417 | 1.5e-07 | 2.1e-07 | 179 |
| Parakeet NumPy functional TF32 | 6.132 | Not run on this backend | 9.692 | — | 7.8e-05 | — | 210 |
| Parakeet par.nn.Module TF32 | 6.708 | Not run on this backend | 6.914 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 9.977 | 145.765 | 11.039 | 12.840 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.035 | — | 8.047 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 5.291 | — | 8.659 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.827 | 283.305 | 27.410 | 1.208 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.920 | — | 7.956 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.954 | 1,134.404 | 0.126 | 1.425 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 57.286 | 1,660.328 | 9.890 | 25.886 | 1.8e-07 | 1.2e-07 | 269 |
| Parakeet par.nn.Module FP32 | 55.876 | 1,479.921 | 8.938 | 24.557 | 1.8e-07 | 1.3e-07 | 242 |
| Parakeet NumPy functional TF32 | 22.823 | Not run on this backend | 9.866 | — | 8.1e-05 (4 outlier leaves) | — | 293 |
| Parakeet par.nn.Module TF32 | 22.761 | Not run on this backend | 8.828 | — | 8.2e-05 (5 outlier leaves) | — | 266 |
| torch.compile FP32 | 44.436 | 891.337 | 13.966 | 17.664 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.177 | — | 11.668 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.533 | — | 10.857 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.533 | 1,026.453 | 31.376 | 2.314 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.082 | — | 11.182 | — | 8.1e-05 (5 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.27/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.003 | 0.513 |
| Parakeet TF32 PTX | 6.128 | 16.583 |
| Parakeet TF32 NVRTC | 6.220 | 13.166 |
| Parakeet TF32 nvcc | 6.686 | 13.483 |
| torch.compile FP32 | 9.964 | 1.918 |
| torch.compile TF32 | 5.366 | 0.627 |
| torch.compile SDPA TF32 | 5.233 | 0.578 |
| JAX jit FP32 | 10.948 | 32.126 |
| JAX jit TF32 | 4.906 | 7.915 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 34.157 | 2,139.327 | 0.574 | 3.885 |
| Parakeet (2D comprehension) | 24.492 | 2,071.371 | 0.318 | 2.326 |
| PyTorch (CUDA eager) | 301.548 | — | 0.384 | — |
| PyTorch (CUDA torch.compile) | 16.290 | — | 107.971 | — |
| JAX (CUDA jit) | 25.401 | — | 5.456 | — |
| Numba (parallel) | — | 1,153.529 | — | 1.974 |
| PyTorch (shifted stencil) | — | 14,877.416 | — | 14.932 |
| JAX (jit shifted stencil) | — | 2,650.180 | — | 2.995 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 30.696 | 1,272.675 | 2.450 | 2.132 |
| Parakeet (online parfor, O(N) mem) | 849.979 | 1,907.611 | 1.341 | 2.490 |
| PyTorch (CUDA eager) | 46.326 | — | 0.257 | — |
| PyTorch (CUDA torch.compile) | 17.495 | — | 23.458 | — |
| JAX (CUDA jit) | 12.331 | — | 4.351 | — |
| SciPy (cdist + logsumexp) | — | 21,825.297 | — | 22.022 |
| Numba (parallel online) | — | 1,027.334 | — | 3.182 |
| PyTorch (cdist + logsumexp) | — | 2,590.453 | — | 2.677 |
| JAX (jit + logsumexp) | — | 1,393.836 | — | 1.335 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.229 | 623.654 | 0.260 | 0.833 |
| Parakeet (NumPy vectorized) | 10.921 | 654.167 | 0.552 | 1.078 |
| PyTorch (CUDA eager) | 869.451 | — | 0.870 | — |
| JAX (CUDA jit) | 34.710 | — | 0.175 | — |
| NumPy (vectorized RK4) | — | 26,718.735 | — | 27.509 |
| Numba (parallel) | — | 609.998 | — | 1.300 |
| PyTorch (vectorized RK4) | — | 10,184.461 | — | 8.459 |
| JAX (jit + fori_loop) | — | 4,836.720 | — | 4.888 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 815.141 | 782.871 | 1.451 | 1.417 |
| Parakeet (par.value_and_grad) | 67.391 | 3,008.530 | 0.779 | 2.849 |
| Parakeet (closed-form grad) | 68.102 | 3,038.533 | 0.673 | 3.205 |
| PyTorch (CUDA autograd) | 34.913 | — | 0.127 | — |
| JAX (CUDA jit + value_and_grad) | 31.148 | — | 0.438 | — |
| NumPy (vectorized GD) | — | 2,564.022 | — | 2.928 |
| Numba (parallel) | — | 119.907 | — | 1.482 |
| PyTorch (autograd GD) | — | 6,976.984 | — | 7.854 |
| JAX (jit + value_and_grad) | — | 2,857.070 | — | 3.027 |
| scikit-learn (L-BFGS solver) | — | 677.442 | — | 0.600 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.187 | 17.468 | 0.337 | 0.689 |
| JAX (sorted segment sum) | 6.653 | — | 0.181 | — |
| Parakeet (comprehension) | Not run on this backend | 15.075 | — | 0.295 |
| Parakeet (loop, 1T) | Not run on this backend | 15.586 | — | 0.315 |
| SciPy (scipy.sparse CSR) | — | 53.207 | — | 0.054 |
| Numba (parallel) | — | 15.286 | — | 1.049 |
| PyTorch (sparse CSR mm) | — | 18.780 | — | 0.055 |
| JAX (jit segment_sum) | — | 170.031 | — | 0.402 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.211 | 1.407 | 0.354 | 0.264 |
| JAX (batched anti-diagonals) | 4.486 | — | 0.165 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.994 | — | 0.263 |
| Numba (parallel) | — | 0.890 | — | 0.996 |
| NumPy (anti-diagonal batched) | — | 1,026.962 | — | 1.056 |
| PyTorch (anti-diagonal batched) | — | 162.096 | — | 0.240 |
| JAX (vmap + lax.scan) | — | 54.887 | — | 0.398 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.282 | 2.314 | 0.384 | 0.286 |
| JAX (jit + lax.scan) | 3.512 | 31.764 | 0.150 | 0.239 |
| NumPy (batched vectorized) | — | 374.618 | — | 0.391 |
| Numba (parallel) | — | 5.965 | — | 1.758 |
| PyTorch (batched vectorized) | — | 87.494 | — | 0.111 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.244 | 3.801 | 0.489 | 1.979 |
| Parakeet (par.map) | 0.233 | Not run on this backend | 0.276 | — |
| Parakeet (comprehension) | 0.212 | 3.753 | 0.282 | 0.191 |
| PyTorch (torch.compile) | 0.144 | — | 2.983 | — |
| PyTorch (eager) | 0.660 | — | 0.065 | — |
| JAX (jit) | 0.350 | — | 0.168 | — |
| Parakeet (par operators) | Not run on this backend | 3.583 | — | 0.217 |
| Parakeet (loop, 1T) | Not run on this backend | 3.772 | — | 0.203 |
| NumPy (broadcast) | — | 108.303 | — | 0.132 |
| Numba (parallel) | — | 1.910 | — | 0.931 |
| Numba (1T) | — | 87.760 | — | 0.329 |
| PyTorch (CPU) | — | 1,127.743 | — | 1.257 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.180 | Not run on this backend | 0.240 | — |
| Parakeet (comprehension) | 0.184 | 3.508 | 0.264 | 0.188 |
| JAX (jit) | 4.280 | — | 0.120 | — |
| Parakeet (par operators) | Not run on this backend | 3.476 | — | 0.193 |
| Parakeet (loop, 1T) | Not run on this backend | 89.113 | — | 0.251 |
| NumPy (vectorized) | — | 1,062.431 | — | 0.719 |
| Numba (parallel) | — | 6.186 | — | 0.596 |
| Numba (1T) | — | 84.131 | — | 0.272 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.390 | Not run on this backend | 0.465 | — |
| Parakeet (NumPy) | 0.395 | 1.062 | 0.447 | 0.214 |
| Parakeet (comprehension) | 0.390 | 0.956 | 0.462 | 0.230 |
| PyTorch (torch.compile) | 0.484 | — | 1.193 | — |
| JAX (jit) | 0.468 | — | 1.814 | — |
| Parakeet (par operators) | Not run on this backend | 1.015 | — | 0.221 |
| Parakeet (loop, 1T) | Not run on this backend | 18.667 | — | 0.307 |
| NumPy (broadcast) | — | 980.456 | — | 0.980 |
| Numba (parallel) | — | 2.122 | — | 0.517 |
| PyTorch (broadcast) | — | 328.415 | — | 0.319 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.515 | 7.852 | 0.374 | 0.341 |
| Parakeet (par.parfor) | 0.499 | Not run on this backend | 0.299 | — |
| Parakeet (comprehension) | 0.687 | 13.584 | 0.455 | 0.349 |
| PyTorch (torch.compile) | 0.290 | — | 3.721 | — |
| JAX (jit) | 2.132 | — | 0.115 | — |
| Parakeet (par operators) | Not run on this backend | 10.197 | — | 0.290 |
| Parakeet (loop, 1T) | Not run on this backend | 16.465 | — | 0.272 |
| NumPy (slicing) | — | 23.462 | — | 0.027 |
| Numba (parallel) | — | 2.004 | — | 0.502 |
| PyTorch (conv2d) | — | 54.546 | — | 0.105 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.457 | Not run on this backend | 0.426 | — |
| JAX (associative_scan) | 0.843 | — | 1.448 | — |
| Parakeet (parallel scan) | Not run on this backend | 16.370 | — | 0.396 |
| Parakeet (SciPy lfilter) | Not run on this backend | 16.247 | — | 0.219 |
| Parakeet (1T) | Not run on this backend | 32.421 | — | 0.203 |
| SciPy (lfilter) | — | 65.180 | — | 0.065 |
| Numba (1T) | — | 25.758 | — | 0.149 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.597 | 11.352 | 0.857 | 0.496 |
| Parakeet (comprehension) | 1.525 | 11.893 | 0.757 | 0.509 |
| PyTorch (torch.compile) | 0.439 | — | 2.490 | — |
| JAX (jit) | 0.870 | — | 0.525 | — |
| Parakeet (loop, 1T) | Not run on this backend | 79.371 | — | 0.387 |
| NumPy (matmul + add.at) | — | 140.708 | — | 0.149 |
| Numba (parallel) | — | 8.921 | — | 3.066 |
| PyTorch (cdist + scatter) | — | 260.162 | — | 0.268 |
| scikit-learn (KMeans, 1 iter) | — | 49.203 | — | 0.093 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.27/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.272 | Not run on this backend | 0.487 | — |
| Parakeet (Biotite sequences to score) | 14.906 | 4.196 | 0.642 | 0.557 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.894 | — | 0.341 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.294 | — | 0.524 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.873 | — | 0.581 |
| Biopython (C PairwiseAligner) | — | 15.143 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.183 | — | 0.025 |
| parasail (C SIMD) | — | 12.594 | — | 0.013 |
| Numba (parallel) | — | 0.360 | — | 1.247 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.909 | Not run on this backend | 0.805 | — |
| Parakeet (list[str] to result) | 4.488 | 1.861 | 0.604 | 0.325 |
| Parakeet (pandas Arrow strings to result) | 4.362 | 1.240 | 0.342 | 0.334 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.667 | — | 0.709 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.730 | — | 0.286 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.986 | — | 0.252 |
| edlib (C++ Myers) | — | 7.457 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.113 | — | 0.005 |
| Numba (parallel) | — | 0.140 | — | 2.374 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.306 | Not run on this backend | 1.508 | — |
| PyTorch (torch.compile float32) | 0.762 | — | 2.459 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 42.788 | — | 2.206 |
| Parakeet (tiled, 1T) | Not run on this backend | 58.326 | — | 0.467 |
| Parakeet (naive loop, 1T) | Not run on this backend | 57.949 | — | 0.240 |
| RDKit (C++ BulkTanimoto) | — | 361.372 | — | 0.356 |
| Numba (parallel) | — | 2.111 | — | 0.784 |
| SciPy (cdist jaccard) | — | 7,675.969 | — | 7.749 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.840 | Not run on this backend | 4.424 | — |
| Parakeet (comprehension) | 0.885 | Not run on this backend | 4.699 | — |
| Parakeet (Biotite atoms to result) | 1.789 | Not run on this backend | 4.403 | — |
| PyTorch (batched SVD) | 1.825 | 6.873 | 0.833 | 0.080 |
| Parakeet (par.map, multicore) | Not run on this backend | 0.905 | — | 3.123 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.853 | — | 2.747 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.578 | — | 2.320 |
| NumPy (batched SVD) | — | 27.111 | — | 0.027 |
| Biotite (batched f32) | — | 26.640 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 1.694 | — | 2.943 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.428 | Not run on this backend | 0.321 | — |
| PyTorch (scatter_add) | 0.862 | — | 0.028 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 21.519 | — | 0.324 |
| Parakeet (scatter, 1T) | Not run on this backend | 24.280 | — | 0.236 |
| Parakeet (naive loop, 1T) | Not run on this backend | 21.383 | — | 0.229 |
| NumPy (6× bincount) | — | 32.762 | — | 0.036 |
| Numba (1T) | — | 7.519 | — | 0.277 |
| Numba (parallel) | — | 76.835 | — | 3.177 |
| PyTorch (scatter) | — | 27.741 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.163 | 1.743 | 0.654 | 0.393 |
| Parakeet (par.parfor) | 0.155 | 0.979 | 0.379 | 0.278 |
| Parakeet (NumPy) | 0.374 | 5.478 | 1.534 | 1.439 |
| Parakeet (Biotite atoms to result) | 1.561 | Not run on this backend | 5.470 | — |
| PyTorch (torch.compile) | 0.094 | — | 2.091 | — |
| JAX (jit) | 0.257 | — | 0.413 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.028 | — | 0.261 |
| NumPy (broadcast) | — | 33.251 | — | 0.039 |
| Biotite (dihedral) | — | 42.139 | — | 0.043 |
| Numba (parallel) | — | 5.999 | — | 0.921 |
| PyTorch (vectorized) | — | 11.252 | — | 0.025 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 5.727 | — | 4.588 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.856 | Not run on this backend | 0.440 | — |
| Parakeet (filter_pairs) | 4.009 | Not run on this backend | 0.503 | — |
| Parakeet (Biotite atoms to result) | 5.435 | 3.495 | 0.398 | 0.319 |
| PyTorch (cdist + nonzero) | 0.897 | — | 0.038 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.193 | — | 0.829 |
| Parakeet (filtered comprehension) | Not run on this backend | 1.658 | — | 0.280 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.755 | — | 0.293 |
| Parakeet (loop, 1T) | Not run on this backend | 18.297 | — | 0.264 |
| SciPy (cKDTree.query_pairs) | — | 5.804 | — | 0.006 |
| Biotite (CellList) | — | 7.943 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.405 | — | 1.255 |
| SciPy (cdist full matrix) | — | 109.568 | — | 0.109 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 138.577 | 177.441 | 0.734 | 0.626 |
| Parakeet (FASTQ text pairs to result) | 198.252 | 198.093 | 0.757 | 0.593 |
| Parakeet (read comprehension) | Not run on this backend | 182.620 | — | 0.718 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 561.754 | — | 0.962 |
| Numba (parallel rolling) | — | 526.355 | — | 4.103 |
| Biotite (KmerAlphabet) | — | 5,202.942 | — | 10.659 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.766 | Not run on this backend | 0.864 | — |
| Parakeet (list[str] to result) | 7.535 | 3.238 | 0.264 | 0.200 |
| Parakeet (packed, multicore) | Not run on this backend | 0.898 | — | 0.630 |
| Parakeet (packed, 1T) | Not run on this backend | 9.476 | — | 0.538 |
| Numba (same unitig scoring, parallel) | — | 0.294 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 15.250 | Not run on this backend | 0.883 | — |
| Parakeet (list[str] to abundance) | 54.702 | 58.190 | 1.179 | 0.859 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 9.242 | — | 0.733 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 133.284 | — | 0.729 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 72.827 | — | 0.640 |
| Numba (parallel EC + EM) | — | 10.578 | — | 4.664 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.644 | 4.083 | 2.191 | 1.106 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.405 | — | 1.868 |
| Parakeet (1T) | Not run on this backend | 24.398 | — | 0.031 |
| Numba (parallel, 32T) | — | 13.343 | — | 12.886 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,063.287 | — | 2.023 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.391 | 1.495 | 0.791 | 0.695 |
| Parakeet (pandas, dense keys) | 1.329 | 2.249 | 0.489 | 1.035 |
| Parakeet (SeriesGroupBy .agg) | 1.505 | 2.293 | 0.325 | 0.633 |
| Parakeet (pandas, dynamic keys) | 9.537 | 3.492 | 0.881 | 1.116 |
| Parakeet (direct pd.DataFrame) | 11.223 | 23.822 | 0.618 | 1.141 |
| pandas (eager) | — | 27.747 | — | 0.040 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 53.325 | 81.327 | 1.041 | 1.528 |
| Parakeet (direct pd.DataFrame) | 53.598 | 87.203 | 0.897 | 1.526 |
| pandas (eager) | — | 51.792 | — | 0.047 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 20.075 | 23.486 | 0.812 | 1.305 |
| Parakeet (direct pd.DataFrame) | 23.762 | 25.819 | 0.526 | 0.895 |
| pandas (eager) | — | 8.262 | — | 0.025 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.050 | 1.654 | 0.348 | 0.415 |
| Parakeet (direct pd.DataFrame) | 1.731 | 2.862 | 0.225 | 0.368 |
| pandas (eager) | — | 4.860 | — | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.642 | 2.271 | 0.593 | 0.961 |
| Parakeet (direct pd.Series) | 6.838 | 2.495 | 0.447 | 0.596 |
| pandas (eager) | — | 21.428 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.981 | 5.816 | 0.558 | 0.557 |
| Parakeet (direct pd.Series) | 11.094 | 6.135 | 0.379 | 0.368 |
| pandas (eager) | — | 43.244 | — | 0.039 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.113 | 1.843 | 0.334 | 0.478 |
| Parakeet (direct pd.Series Arrow) | 1.335 | 2.204 | 0.212 | 0.295 |
| pandas (eager, object str) | — | 17.795 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 18.160 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.333 | 10.174 | 0.433 | 0.668 |
| Parakeet (direct pd.Series Float64) | 11.589 | 12.333 | 0.410 | 0.394 |
| pandas (eager) | — | 27.007 | — | 0.032 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.292 | 2.583 | 0.270 | 0.363 |
| Parakeet (direct pd.DataFrame) | 1.704 | 3.420 | 0.192 | 0.321 |
| pandas (eager) | — | 24.782 | — | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.978 | 0.287 | 0.206 | 0.231 |
| Python class + NumPy (eager) | — | 1.336 | — | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.681 | 2.293 | 0.208 | 0.179 |
| Parakeet (Alphabet LUT) | 1.663 | 0.982 | 0.179 | 0.177 |
| Parakeet (loop) | 1.137 | Not run on this backend | 0.183 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.536 | — | 0.233 |
| NumPy (broadcast) | — | 14.816 | — | 0.019 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 17.241 | 1.581 | 1.050 | 1.354 |
| pandas (eager) | — | 0.382 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.008 | 0.875 | 0.237 | 0.280 |
| pandas (eager) | — | 0.906 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.421 | 2.131 | 0.270 | 0.317 |
| pandas (eager) | — | 4.351 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.085 | 1.964 | 0.302 | 0.436 |
| pandas (eager) | — | 5.685 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.418 | 0.789 |
| Parakeet (comprehension) | 0.320 | 0.394 |
| Parakeet (par.* combinators) | 0.388 | 0.398 |
| Parakeet (par.map) | 0.426 | 0.391 |
| Parakeet (for loop) | 0.373 | 0.384 |
| Numba (parallel) | 0.052 | 1.004 |
| Faiss (IndexFlatL2) | 0.064 | 0.004 |
| SciPy (cKDTree) | 8.424 | 0.009 |
| scikit-learn (brute) | 1.125 | 0.019 |
| PyKeOps | 0.090 | 6.087 |
| PyTorch (cdist) | 236.019 | 0.301 |
| NumPy | 9.288 | 0.029 |
| JAX jit (blocked GEMM) | 0.561 | 0.230 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.161 | 0.403 |
| Parakeet (par.nn helpers) | 1.100 | 0.307 |
| Parakeet (comprehension) | 0.992 | 0.325 |
| Parakeet (par.* combinators) | 1.112 | 0.283 |
| Parakeet (for loop) | 0.944 | 0.284 |
| Numba (parallel) | 0.120 | 1.779 |
| PyKeOps | 0.258 | 6.321 |
| SciPy (cdist) | 1.759 | 0.010 |
| PyTorch (cdist) | 247.436 | 0.249 |
| NumPy | 10.175 | 0.011 |
| JAX jit (blocked GEMM) | 1.218 | 0.101 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.453 | 0.003 |
| Parakeet (comprehension) | 1.346 | 0.002 |
| Parakeet (par.* combinators) | 1.202 | 0.002 |
| Parakeet (par.map) | 1.346 | 0.002 |
| Parakeet (for loop) | 1.199 | 0.002 |
| Numba (parallel) | 2.878 | 0.004 |
| Faiss (IndexFlatL2) | 1.002 | 0.010 |
| SciPy (cKDTree) | 14.451 | 0.018 |
| scikit-learn (brute) | 18.102 | 0.020 |
| PyKeOps | 2.172 | 0.005 |
| PyTorch (cdist) | 263.877 | 0.261 |
| NumPy | 258.024 | 0.289 |
| JAX jit (blocked GEMM) | 5.471 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.180 | 0.006 |
| Parakeet (par.nn helpers) | 5.213 | 0.006 |
| Parakeet (comprehension) | 5.112 | 0.006 |
| Parakeet (par.* combinators) | 5.095 | 0.006 |
| Parakeet (for loop) | 4.263 | 0.005 |
| Numba (parallel) | 4.251 | 0.005 |
| PyKeOps | 4.465 | 0.006 |
| SciPy (cdist) | 82.458 | 0.093 |
| PyTorch (cdist) | 286.755 | 0.256 |
| NumPy | 302.230 | 0.309 |
| JAX jit (blocked GEMM) | 12.056 | 0.127 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.454 | 0.727 |
| Parakeet (par.nn helpers) | 1.489 | 0.709 |
| Parakeet (par.* combinators) | 1.470 | 0.848 |
| PyTorch SDPA | 628.238 | 0.885 |
| NumPy | 7.247 | 0.023 |
| JAX jit (causal SDPA) | 2.947 | 0.170 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.492 | 0.357 |
| Parakeet (par.nn helpers) | 1.436 | 0.354 |
| Parakeet (par.* combinators) | 1.451 | 0.403 |
| PyTorch (cross_entropy) | 0.516 | 0.007 |
| NumPy | 3.407 | 0.004 |
| JAX jit (blocked logsumexp) | 3.652 | 0.150 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.525 | 0.311 |
| Parakeet (comprehension) | 0.431 | 0.309 |
| Parakeet (NumPy broadcast) | 0.428 | 0.298 |
| Parakeet (for loop) | 0.429 | 0.292 |
| Numba (parallel) | 0.323 | 3.023 |
| Numba (serial) | 0.260 | 0.360 |
| PyTorch (scatter_add) | 0.444 | 0.002 |
| NumPy | 0.696 | 0.001 |
| JAX jit (segment sum) | 0.709 | 0.102 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.27 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`aeb9e605cdc1`](https://github.com/iskandr/parakeet/commit/aeb9e605cdc1f2ab7e7dde5ab90c042aaced7542).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.27/benchmarks)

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
| Parakeet (planned) | 0.151 | 0.525 | 0.742 | 0.582 |
| Parakeet (source order) | 0.147 | 0.476 | 0.298 | 0.185 |
| JAX jit (factored) | 0.205 | 0.696 | 0.213 | 0.120 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.091 | 0.429 | 0.501 | 0.206 |
| Parakeet (source order) | 0.838 | 0.370 | 0.386 | 0.177 |
| JAX jit (factored) | 0.135 | 0.216 | 0.190 | 0.087 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.095 | 0.534 | 0.505 | 0.214 |
| Parakeet (source order) | 0.920 | 0.866 | 0.413 | 0.221 |
| JAX jit (factored) | 0.237 | 0.615 | 0.116 | 0.079 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.214 | 1.002 | 1.027 | 0.204 |
| Parakeet (separate projections) | 0.209 | 1.022 | 1.410 | 0.203 |
| JAX jit (factored) | 0.348 | 3.618 | 4.390 | 0.083 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.102 | Not run on this backend | 0.210 | — |
| Parakeet (NVRTC) | 0.096 | Not run on this backend | 0.095 | — |
| JAX jit | 0.239 | 0.774 | 0.092 | 0.018 |
| Parakeet (CPU) | Not run on this backend | 0.484 | — | 0.336 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.307 | 3.468 | 0.782 | 0.820 |
| JAX jit (sorted segment reductions) | 0.502 | 5.967 | 0.410 | 0.469 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.399 | 2.037 | 0.335 | 0.294 |
| JAX jit (rolling hyperplane JVP) | 3.145 | 7.549 | 0.214 | 0.305 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.485 | 1.692 | 0.554 | 0.668 |
| JAX jit (rolling hyperplanes) | 3.307 | 3.729 | 0.215 | 0.345 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.850 | 1.197 | 0.479 | 0.605 |
| Parakeet (Arrow input) | 4.981 | 8.489 | 0.276 | 0.223 |
| pandas Categorical | — | 0.069 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.088 | 2.211 | 0.201 | 0.179 |
| JAX jit (static dictionary) | 0.136 | 0.426 | 0.077 | 0.105 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.146 | 0.703 | 0.422 | 0.558 |
| JAX jit (packed gather) | 0.224 | 1.004 | 0.102 | 0.115 |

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
| Parakeet | 0.365 | 1.637 | 2.125 | 0.267 |
| PyTorch matmul | 0.033 | 74.003 | 0.188 | 0.071 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.371 | 2.587 | 1.442 | 0.266 |
| PyTorch matmul | 0.054 | 7.213 | 0.001 | 0.008 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.365 | 1.263 | 2.051 | 0.252 |
| PyTorch matmul | 0.029 | 72.159 | 0.137 | 0.077 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.369 | 1.338 | 1.306 | 0.250 |
| PyTorch matmul | 0.053 | 8.540 | 0.000 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.947 | 2.832 | 0.005 | 0.458 |
| PyTorch eager | 0.381 | 12.242 | 0.002 | 0.005 |
| torch.compile | 0.428 | 0.463 | 1.304 | 2.309 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 11.733 | 197.688 | 6.246 | 10.886 |
| PyTorch eager | 4.987 | 46.317 | 0.006 | 0.187 |
| torch.compile | 2.316 | 26.727 | 4.283 | 5.111 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.392 | 1.717 | 2.522 | 0.933 |
| PyTorch eager | 0.053 | 19.016 | 0.095 | 0.030 |
| torch.compile | 0.106 | 0.286 | 3.292 | 5.886 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.433 | 2.118 | 3.008 | 0.842 |
| xarray with CuPy | 0.536 | — | 0.234 | — |
| xarray with NumPy | — | 3.515 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.489 | 2.327 | 0.601 | 1.889 |
| xarray with CuPy | 0.752 | — | 0.123 | — |
| xarray with NumPy | — | 9.420 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.227 | 2.698 | 0.428 | 0.351 |
| CuPy sparse | 0.536 | — | 9.699 | — |
| SciPy sparse | — | 7.237 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.372 | 1.815 | 0.522 | 0.377 |
| CuPy | 2.476 | — | 6.161 | — |
| Parakeet (Arrow batch to result) | 3.139 | 2.888 | 0.006 | 0.002 |
| NumPy | — | 0.517 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.821 | 19.810 | 3.436 | 1.036 |
| CuPy | 0.821 | — | 1.105 | — |
| NumPy | — | 3.802 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.226 | 0.654 | 1.696 | 1.179 |
| CuPy | 0.747 | — | 1.764 | — |
| NumPy | — | 10.234 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.382 | 1.090 | 0.614 | 0.624 |
| CuPy | 0.404 | — | 1.064 | — |
| NumPy | — | 0.730 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.171 | 0.730 | 1.291 | 0.508 |
| CuPy | 0.248 | — | 0.287 | — |
| NumPy | — | 0.484 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 1.689 | 0.795 | 0.873 |
| CuPy | 0.783 | — | 0.092 | — |
| NumPy | — | 1.342 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.171 | 0.604 | 0.922 | 0.292 |
| CuPy | 0.105 | — | 0.258 | — |
| NumPy | — | 0.433 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.247 | 0.189 | 0.208 | 0.185 |
| RDKit bulk (CPU) | 0.026 | 0.034 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.611 | 9.048 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.059 | 5.493 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.27/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.205 | 0.785 | 0.581 | 0.649 |
| JAX ragged_dot | 0.304 | 5.395 | 3.029 | 0.165 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.162 | 0.552 | 0.229 | 0.228 |
| CuPy | 0.364 | — | 0.645 | — |
| NumPy | — | 1.655 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.153 | 0.371 | 0.198 | 0.193 |
| CuPy | 0.226 | — | 0.184 | — |
| NumPy | — | 0.975 | — | 0.002 |

<!-- end measurements -->
