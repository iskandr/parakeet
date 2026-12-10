# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.7 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.7) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.608 | 418.133 | 1.049 | 1.234 |
| Parakeet (comprehension) | 29.639 | 416.639 | 0.298 | 0.787 |
| Parakeet (par.* combinators) | 31.562 | 350.299 | 0.782 | 0.734 |
| Parakeet (par.map) | 29.581 | 415.132 | 0.289 | 0.799 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.047 | — | 0.212 | — |
| torch.compile | 19.170 | — | 5.406 | — |
| torch.compile (broadcast) | 78.298 | — | 6.844 | — |
| JAX jit | 130.749 | — | 0.311 | — |
| JAX jit (blocked GEMM) | 24.563 | 731.631 | 2.000 | 0.849 |
| Faiss (IndexFlatL2) | 17.528 | 1,238.747 | 0.090 | 1.339 |
| PyKeOps | 42.898 | 1,223.874 | 0.146 | 7.453 |
| Numba (parallel) | — | 1,698.847 | — | 2.698 |
| SciPy (cKDTree) | — | 8,763.564 | — | 9.930 |
| scikit-learn (brute) | — | 9,768.974 | — | 9.793 |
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
| Parakeet (NumPy style) · untiled | 7.376 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.464 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.443 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.499 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.263 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.564 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.246 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.556 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.739 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.960 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 112.508 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.800 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.619 | 1,687.098 | 1.984 | 2.063 |
| Parakeet (par.nn helpers) | 68.607 | 1,689.267 | 0.320 | 1.927 |
| Parakeet (comprehension) | 68.281 | 1,682.947 | 1.028 | 1.940 |
| Parakeet (par.* combinators) | 68.313 | 1,691.211 | 0.330 | 1.932 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.991 | — | 0.089 | — |
| torch.compile | 36.657 | — | 3.738 | — |
| torch.compile (broadcast) | 96.643 | — | 3.225 | — |
| JAX jit | 148.789 | — | 6.787 | — |
| JAX jit (blocked GEMM) | 48.844 | 4,095.563 | 1.340 | 4.628 |
| PyKeOps | 46.799 | 2,276.229 | 0.137 | 8.308 |
| Numba (parallel) | — | 2,303.845 | — | 3.984 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.136 | 382.142 | 2.894 | 0.809 |
| Parakeet (par.nn helpers) | 20.048 | 402.631 | 0.248 | 0.800 |
| Parakeet (par.* combinators) | 15.070 | 389.983 | 2.848 | 0.928 |
| CuPy | 124.664 | — | 4.862 | — |
| PyTorch SDPA | 13.784 | 94,450.599 | 0.061 | 100.118 |
| torch.compile | 13.874 | — | 0.116 | — |
| JAX jit | 23.838 | — | 2.978 | — |
| JAX jit (causal SDPA) | 23.651 | 1,753.498 | 0.512 | 1.799 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 11.514 | 7.895 | 0.424 | 0.309 |
| Parakeet (comprehension) | 11.513 | 11.611 | 0.354 | 0.294 |
| Parakeet (NumPy broadcast) | 11.524 | 10.737 | 0.270 | 0.307 |
| Parakeet (for loop) | 11.507 | 10.878 | 0.309 | 0.285 |
| CuPy | 22.727 | — | 0.878 | — |
| PyTorch (scatter_add) | 22.706 | 60.374 | 0.060 | 0.061 |
| torch.compile | 11.385 | — | 0.912 | — |
| JAX jit | 12.401 | — | 0.164 | — |
| JAX jit (segment sum) | 21.727 | 56.868 | 0.154 | 0.151 |
| Numba (parallel) | — | 11.720 | — | 2.326 |
| Numba (serial) | — | 38.995 | — | 0.411 |
| NumPy | — | 121.949 | — | 0.108 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 107.971 | Not run on this backend | 1.294 | — |
| Parakeet (BFS->DFS, CUDA) | 113.812 | Not run on this backend | 1.182 | — |
| XGBoost (CUDA hist, 1 tree) | 4.421 | — | 0.063 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 22.268 | — | 0.970 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 12.962 | — | 1.033 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 22.835 | — | 0.853 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 12.268 | — | 1.185 |
| scikit-learn (HistGB) | — | 73.484 | — | 0.099 |
| LightGBM (1 tree) | — | 3.418 | — | 0.036 |
| XGBoost (hist, 1 tree) | — | 2.859 | — | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 66.687 | Not run on this backend | 0.070 | — |
| Parakeet (BFS->DFS, CUDA) | 72.620 | Not run on this backend | 0.078 | — |
| XGBoost (CUDA hist, 1 tree) | 4.472 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 8.076 | — | 0.009 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 4.645 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.531 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 4.776 | — | 0.006 |
| scikit-learn (HistGB) | — | 53.439 | — | 0.070 |
| LightGBM (1 tree) | — | 5.242 | — | 0.024 |
| XGBoost (hist, 1 tree) | — | 2.852 | — | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.587 | 2,082.003 | 1.797 | 2.291 |
| Parakeet (par.nn helpers) | 37.600 | 2,171.899 | 0.225 | 2.298 |
| Parakeet (par.* combinators) | 37.492 | 1,962.508 | 0.562 | 2.365 |
| CuPy | 76.686 | — | 0.627 | — |
| PyTorch (cross_entropy) | 20.250 | 801.246 | 0.020 | 0.783 |
| torch.compile | 13.646 | — | 1.820 | — |
| JAX jit | 16.119 | — | 4.316 | — |
| JAX jit (blocked logsumexp) | 22.550 | 1,771.420 | 0.766 | 1.947 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.524 | 24.042 | 0.418 | 0.171 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.115 | 40.263 | 8.777 | 7.133 | 7.8e-08 | 9.2e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.084 | 34.087 | 4.436 | 7.189 | 6e-08 | 9e-08 | 98 |
| Parakeet NumPy functional TF32 | 1.860 | Not run on this backend | 6.682 | — | 7.1e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 1.786 | Not run on this backend | 4.378 | — | 7.2e-05 | — | 98 |
| torch.compile FP32 | 2.748 | 65.842 | 11.240 | 25.037 | 7.3e-08 | 1e-07 | — |
| torch.compile TF32 | 2.785 | — | 4.447 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.939 | — | 7.628 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.159 | 31.039 | 16.042 | 1.196 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.643 | — | 5.102 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.929 | 259.191 | 0.025 | 0.528 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.825 | 525.244 | 8.484 | 14.271 | 1.9e-07 | 1.9e-07 | 202 |
| Parakeet par.nn.Module FP32 | 11.714 | 409.349 | 6.053 | 12.844 | 2.1e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 5.784 | Not run on this backend | 6.114 | — | 7.8e-05 | — | 202 |
| Parakeet par.nn.Module TF32 | 5.413 | Not run on this backend | 4.316 | — | 7.8e-05 | — | 183 |
| torch.compile FP32 | 8.328 | 134.362 | 9.319 | 11.581 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.586 | — | 7.175 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.932 | — | 7.809 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.228 | 243.231 | 26.760 | 1.196 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.926 | — | 7.199 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.145 | 1,097.863 | 0.055 | 1.497 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 51.871 | 1,946.057 | 8.386 | 25.627 | 1.7e-07 | 1.2e-07 | 295 |
| Parakeet par.nn.Module FP32 | 53.768 | 1,799.906 | 7.979 | 24.938 | 1.8e-07 | 1.2e-07 | 268 |
| Parakeet NumPy functional TF32 | 19.848 | Not run on this backend | 5.857 | — | 8.2e-05 (5 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 22.018 | Not run on this backend | 5.413 | — | 8.2e-05 (5 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.413 | 783.034 | 11.927 | 16.434 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.580 | — | 9.875 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.719 | — | 8.898 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.308 | 1,120.931 | 28.396 | 2.346 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.623 | — | 7.645 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.7/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.968 | 0.479 |
| Parakeet TF32 PTX | 5.161 | 15.123 |
| Parakeet TF32 NVRTC | 5.505 | 12.591 |
| Parakeet TF32 nvcc | 5.629 | 12.082 |
| torch.compile FP32 | 8.324 | 1.835 |
| torch.compile TF32 | 4.477 | 0.549 |
| torch.compile SDPA TF32 | 4.608 | 0.535 |
| JAX jit FP32 | 9.400 | 27.422 |
| JAX jit TF32 | 4.875 | 6.929 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.371 | 1,250.844 | 0.475 | 2.507 |
| Parakeet (2D comprehension) | 24.402 | 1,021.319 | 0.280 | 1.246 |
| PyTorch (CUDA eager) | 305.825 | — | 0.352 | — |
| PyTorch (CUDA torch.compile) | 16.218 | — | 100.906 | — |
| JAX (CUDA jit) | 25.731 | — | 4.419 | — |
| Numba (parallel) | — | 1,008.497 | — | 1.876 |
| PyTorch (shifted stencil) | — | 17,120.379 | — | 14.510 |
| JAX (jit shifted stencil) | — | 2,330.883 | — | 3.129 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 26.446 | 987.381 | 2.104 | 1.676 |
| Parakeet (online parfor, O(N) mem) | 851.457 | 1,338.339 | 1.262 | 1.798 |
| PyTorch (CUDA eager) | 47.242 | — | 0.237 | — |
| PyTorch (CUDA torch.compile) | 16.297 | — | 21.004 | — |
| JAX (CUDA jit) | 11.525 | — | 3.846 | — |
| SciPy (cdist + logsumexp) | — | 21,491.116 | — | 21.446 |
| Numba (parallel online) | — | 999.155 | — | 3.174 |
| PyTorch (cdist + logsumexp) | — | 2,898.798 | — | 2.921 |
| JAX (jit + logsumexp) | — | 1,061.471 | — | 1.216 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.710 | 606.034 | 0.239 | 0.799 |
| Parakeet (NumPy vectorized) | 10.003 | 623.975 | 0.506 | 1.040 |
| PyTorch (CUDA eager) | 861.739 | — | 0.862 | — |
| JAX (CUDA jit) | 34.458 | — | 0.181 | — |
| NumPy (vectorized RK4) | — | 40,143.897 | — | 37.295 |
| Numba (parallel) | — | 589.475 | — | 1.153 |
| PyTorch (vectorized RK4) | — | 10,130.958 | — | 9.259 |
| JAX (jit + fori_loop) | — | 5,713.005 | — | 5.613 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 814.569 | 616.121 | 1.391 | 0.949 |
| Parakeet (par.value_and_grad) | 67.525 | 2,082.540 | 0.744 | 2.304 |
| Parakeet (closed-form grad) | 67.481 | 1,824.188 | 0.626 | 2.197 |
| PyTorch (CUDA autograd) | 35.401 | — | 0.123 | — |
| JAX (CUDA jit + value_and_grad) | 30.269 | — | 0.338 | — |
| NumPy (vectorized GD) | — | 2,190.757 | — | 2.239 |
| Numba (parallel) | — | 144.667 | — | 1.506 |
| PyTorch (autograd GD) | — | 4,151.595 | — | 4.331 |
| JAX (jit + value_and_grad) | — | 3,273.748 | — | 3.509 |
| scikit-learn (L-BFGS solver) | — | 660.448 | — | 0.594 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.797 | 27.912 | 0.288 | 0.671 |
| JAX (sorted segment sum) | 6.553 | — | 0.153 | — |
| Parakeet (comprehension) | Not run on this backend | 20.849 | — | 0.282 |
| Parakeet (loop, 1T) | Not run on this backend | 28.472 | — | 0.336 |
| SciPy (scipy.sparse CSR) | — | 56.480 | — | 0.066 |
| Numba (parallel) | — | 16.212 | — | 1.064 |
| PyTorch (sparse CSR mm) | — | 20.063 | — | 0.037 |
| JAX (jit segment_sum) | — | 196.048 | — | 0.411 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.160 | 2.354 | 0.324 | 0.259 |
| JAX (batched anti-diagonals) | 3.816 | — | 0.119 | — |
| Parakeet (loop, 1T) | Not run on this backend | 27.754 | — | 0.293 |
| Numba (parallel) | — | 0.860 | — | 1.012 |
| NumPy (anti-diagonal batched) | — | 998.397 | — | 1.020 |
| PyTorch (anti-diagonal batched) | — | 168.431 | — | 0.177 |
| JAX (vmap + lax.scan) | — | 61.950 | — | 0.408 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.240 | 4.032 | 0.353 | 0.277 |
| JAX (jit + lax.scan) | 2.947 | 35.248 | 0.120 | 0.234 |
| NumPy (batched vectorized) | — | 356.877 | — | 0.370 |
| Numba (parallel) | — | 1.479 | — | 1.581 |
| PyTorch (batched vectorized) | — | 77.849 | — | 0.085 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.429 | 3.780 | 0.409 | 1.687 |
| Parakeet (par.map) | 0.178 | Not run on this backend | 0.244 | — |
| Parakeet (comprehension) | 0.177 | 4.116 | 0.224 | 0.190 |
| PyTorch (torch.compile) | 0.112 | — | 2.403 | — |
| PyTorch (eager) | 0.614 | — | 0.056 | — |
| JAX (jit) | 0.241 | — | 0.153 | — |
| Parakeet (par operators) | Not run on this backend | 3.834 | — | 0.213 |
| Parakeet (loop, 1T) | Not run on this backend | 3.819 | — | 0.194 |
| NumPy (broadcast) | — | 119.485 | — | 0.140 |
| Numba (parallel) | — | 2.024 | — | 0.989 |
| Numba (1T) | — | 83.934 | — | 0.320 |
| PyTorch (CPU) | — | 940.019 | — | 1.094 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.141 | Not run on this backend | 0.200 | — |
| Parakeet (comprehension) | 0.144 | 3.583 | 0.228 | 0.179 |
| JAX (jit) | 3.380 | — | 0.100 | — |
| Parakeet (par operators) | Not run on this backend | 3.650 | — | 0.202 |
| Parakeet (loop, 1T) | Not run on this backend | 85.348 | — | 0.242 |
| NumPy (vectorized) | — | 1,320.420 | — | 0.996 |
| Numba (parallel) | — | 5.946 | — | 0.592 |
| Numba (1T) | — | 80.710 | — | 0.275 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.325 | Not run on this backend | 0.425 | — |
| Parakeet (NumPy) | 0.328 | 1.219 | 0.403 | 0.230 |
| Parakeet (comprehension) | 0.326 | 1.186 | 0.421 | 0.229 |
| PyTorch (torch.compile) | 0.416 | — | 1.033 | — |
| JAX (jit) | 0.367 | — | 1.513 | — |
| Parakeet (par operators) | Not run on this backend | 1.249 | — | 0.216 |
| Parakeet (loop, 1T) | Not run on this backend | 18.582 | — | 0.305 |
| NumPy (broadcast) | — | 925.719 | — | 0.923 |
| Numba (parallel) | — | 1.815 | — | 0.533 |
| PyTorch (broadcast) | — | 255.343 | — | 0.276 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.408 | 7.405 | 0.329 | 0.336 |
| Parakeet (par.parfor) | 0.405 | Not run on this backend | 0.265 | — |
| Parakeet (comprehension) | 0.562 | 12.572 | 0.374 | 0.336 |
| PyTorch (torch.compile) | 0.234 | — | 3.030 | — |
| JAX (jit) | 1.649 | — | 0.066 | — |
| Parakeet (par operators) | Not run on this backend | 10.774 | — | 0.282 |
| Parakeet (loop, 1T) | Not run on this backend | 16.274 | — | 0.256 |
| NumPy (slicing) | — | 23.300 | — | 0.026 |
| Numba (parallel) | — | 1.901 | — | 0.501 |
| PyTorch (conv2d) | — | 33.775 | — | 0.053 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.178 | Not run on this backend | 0.378 | — |
| JAX (associative_scan) | 0.647 | — | 1.400 | — |
| Parakeet (parallel scan) | Not run on this backend | 11.242 | — | 0.241 |
| Parakeet (SciPy lfilter) | Not run on this backend | 10.488 | — | 0.362 |
| Parakeet (1T) | Not run on this backend | 28.807 | — | 0.194 |
| SciPy (lfilter) | — | 59.681 | — | 0.060 |
| Numba (1T) | — | 21.757 | — | 0.145 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.165 | 13.269 | 0.761 | 0.485 |
| Parakeet (comprehension) | 1.181 | 14.345 | 0.653 | 0.496 |
| PyTorch (torch.compile) | 0.405 | — | 1.743 | — |
| JAX (jit) | 0.728 | — | 0.400 | — |
| Parakeet (loop, 1T) | Not run on this backend | 79.823 | — | 0.376 |
| NumPy (matmul + add.at) | — | 137.203 | — | 0.129 |
| Numba (parallel) | — | 8.847 | — | 2.937 |
| PyTorch (cdist + scatter) | — | 207.972 | — | 0.214 |
| scikit-learn (KMeans, 1 iter) | — | 45.517 | — | 0.091 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.7/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.393 | Not run on this backend | 0.448 | — |
| Parakeet (Biotite sequences to score) | 14.874 | 3.732 | 0.617 | 0.450 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.866 | — | 0.318 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.405 | — | 0.488 |
| Parakeet (traceback, 1T) | Not run on this backend | 16.292 | — | 0.454 |
| Biopython (C PairwiseAligner) | — | 14.366 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 23.637 | — | 0.024 |
| parasail (C SIMD) | — | 12.074 | — | 0.012 |
| Numba (parallel) | — | 0.358 | — | 1.251 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.003 | Not run on this backend | 0.712 | — |
| Parakeet (list[str] to result) | 3.900 | 1.840 | 0.538 | 0.290 |
| Parakeet (pandas Arrow strings to result) | 3.700 | 1.596 | 0.307 | 0.295 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.673 | — | 0.656 |
| Parakeet (Myers, 1T) | Not run on this backend | 4.523 | — | 0.241 |
| Parakeet (naive DP, multicore) | Not run on this backend | 3.768 | — | 0.231 |
| edlib (C++ Myers) | — | 6.816 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.722 | — | 0.005 |
| Numba (parallel) | — | 0.136 | — | 2.327 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.261 | Not run on this backend | 1.447 | — |
| PyTorch (torch.compile float32) | 0.634 | — | 2.139 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 17.689 | — | 1.794 |
| Parakeet (tiled, 1T) | Not run on this backend | 51.673 | — | 0.419 |
| Parakeet (naive loop, 1T) | Not run on this backend | 54.948 | — | 0.219 |
| RDKit (C++ BulkTanimoto) | — | 291.225 | — | 0.291 |
| Numba (parallel) | — | 1.811 | — | 0.776 |
| SciPy (cdist jaccard) | — | 7,533.145 | — | 7.489 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.684 | Not run on this backend | 3.893 | — |
| Parakeet (comprehension) | 0.716 | Not run on this backend | 3.982 | — |
| Parakeet (Biotite atoms to result) | 1.476 | Not run on this backend | 4.030 | — |
| PyTorch (batched SVD) | 1.503 | 6.989 | 0.721 | 0.021 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.003 | — | 2.985 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.056 | — | 2.529 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.357 | — | 1.969 |
| NumPy (batched SVD) | — | 26.553 | — | 0.026 |
| Biotite (batched f32) | — | 26.440 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.177 | — | 2.661 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.317 | Not run on this backend | 0.242 | — |
| PyTorch (scatter_add) | 0.746 | — | 0.026 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 25.983 | — | 0.307 |
| Parakeet (scatter, 1T) | Not run on this backend | 27.909 | — | 0.213 |
| Parakeet (naive loop, 1T) | Not run on this backend | 19.646 | — | 0.204 |
| NumPy (6× bincount) | — | 46.916 | — | 0.047 |
| Numba (1T) | — | 8.390 | — | 0.257 |
| Numba (parallel) | — | 48.314 | — | 3.160 |
| PyTorch (scatter) | — | 29.157 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.141 | 2.356 | 0.559 | 0.374 |
| Parakeet (par.parfor) | 0.137 | 1.184 | 0.338 | 0.294 |
| Parakeet (NumPy) | 0.302 | 6.142 | 1.247 | 1.513 |
| Parakeet (Biotite atoms to result) | 1.363 | Not run on this backend | 4.139 | — |
| PyTorch (torch.compile) | 0.074 | — | 1.523 | — |
| JAX (jit) | 0.204 | — | 0.380 | — |
| Parakeet (loop, 1T) | Not run on this backend | 10.614 | — | 0.250 |
| NumPy (broadcast) | — | 37.618 | — | 0.045 |
| Biotite (dihedral) | — | 41.592 | — | 0.045 |
| Numba (parallel) | — | 0.375 | — | 0.968 |
| PyTorch (vectorized) | — | 10.226 | — | 0.014 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 7.244 | — | 4.244 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.114 | Not run on this backend | 0.393 | — |
| Parakeet (filter_pairs) | 2.798 | Not run on this backend | 0.462 | — |
| Parakeet (Biotite atoms to result) | 4.787 | 3.883 | 0.369 | 0.304 |
| PyTorch (cdist + nonzero) | 0.823 | — | 0.046 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.496 | — | 0.833 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.096 | — | 0.278 |
| Parakeet (par.filter_pairs) | Not run on this backend | 2.983 | — | 0.253 |
| Parakeet (loop, 1T) | Not run on this backend | 17.383 | — | 0.261 |
| SciPy (cKDTree.query_pairs) | — | 5.619 | — | 0.006 |
| Biotite (CellList) | — | 8.042 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 1.384 | — | 1.301 |
| SciPy (cdist full matrix) | — | 119.264 | — | 0.111 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 81.795 | 117.831 | 0.617 | 0.544 |
| Parakeet (FASTQ text pairs to result) | 135.463 | 154.085 | 0.639 | 0.602 |
| Parakeet (read comprehension) | Not run on this backend | 133.500 | — | 0.613 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 257.934 | — | 0.631 |
| Numba (parallel rolling) | — | 509.966 | — | 3.957 |
| Biotite (KmerAlphabet) | — | 8,737.676 | — | 9.995 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.724 | Not run on this backend | 1.183 | — |
| Parakeet (list[str] to result) | 6.359 | 3.356 | 0.245 | 0.190 |
| Parakeet (packed, multicore) | Not run on this backend | 1.074 | — | 0.561 |
| Parakeet (packed, 1T) | Not run on this backend | 8.944 | — | 0.471 |
| Numba (same unitig scoring, parallel) | — | 0.305 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.346 | Not run on this backend | 0.815 | — |
| Parakeet (list[str] to abundance) | 53.168 | 57.233 | 1.093 | 0.875 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.155 | — | 0.712 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 140.696 | — | 0.714 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 69.840 | — | 1.109 |
| Numba (parallel EC + EM) | — | 16.086 | — | 4.614 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 18.521 | 4.635 | 1.954 | 1.042 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 3.212 | — | 1.704 |
| Parakeet (1T) | Not run on this backend | 23.462 | — | 0.029 |
| Numba (parallel, 32T) | — | 15.421 | — | 12.663 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 1,997.059 | — | 2.026 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.083 | 1.588 | 0.663 | 0.703 |
| Parakeet (pandas, dense keys) | 1.145 | 1.946 | 0.416 | 0.874 |
| Parakeet (SeriesGroupBy .agg) | 1.129 | 2.137 | 0.280 | 0.498 |
| Parakeet (pandas, dynamic keys) | 9.310 | 3.281 | 0.802 | 1.021 |
| Parakeet (direct pd.DataFrame) | 9.321 | 4.150 | 0.551 | 0.995 |
| pandas (eager) | — | 22.165 | — | 0.023 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 19.393 | 23.390 | 0.958 | 1.290 |
| Parakeet (direct pd.DataFrame) | 19.855 | 28.788 | 0.746 | 1.321 |
| pandas (eager) | — | 44.848 | — | 0.040 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.161 | 20.727 | 0.595 | 1.090 |
| Parakeet (direct pd.DataFrame) | 16.415 | 23.803 | 0.530 | 0.731 |
| pandas (eager) | — | 8.321 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.967 | 1.812 | 0.257 | 0.312 |
| Parakeet (direct pd.DataFrame) | 1.580 | 3.006 | 0.179 | 0.258 |
| pandas (eager) | — | 4.784 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.866 | 1.911 | 0.278 | 0.538 |
| Parakeet (direct pd.Series) | 7.265 | 2.106 | 0.187 | 0.269 |
| pandas (eager) | — | 23.129 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.702 | 5.892 | 0.500 | 0.514 |
| Parakeet (direct pd.Series) | 11.312 | 5.936 | 0.357 | 0.345 |
| pandas (eager) | — | 40.862 | — | 0.031 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.137 | 1.698 | 0.312 | 0.517 |
| Parakeet (direct pd.Series Arrow) | 1.136 | 2.228 | 0.203 | 0.278 |
| pandas (eager, object str) | — | 17.249 | — | 0.020 |
| pandas (eager, pyarrow str) | — | 17.510 | — | 0.020 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.318 | 8.433 | 0.406 | 0.611 |
| Parakeet (direct pd.Series Float64) | 7.383 | 10.002 | 0.302 | 0.356 |
| pandas (eager) | — | 26.525 | — | 0.028 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.067 | 2.474 | 0.249 | 0.323 |
| Parakeet (direct pd.DataFrame) | 1.432 | 3.537 | 0.176 | 0.303 |
| pandas (eager) | — | 25.242 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.875 | 0.375 | 0.192 | 0.219 |
| Python class + NumPy (eager) | — | 2.062 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.370 | 2.362 | 0.173 | 0.168 |
| Parakeet (Alphabet LUT) | 1.437 | 0.974 | 0.163 | 0.170 |
| Parakeet (loop) | 0.971 | Not run on this backend | 0.169 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.450 | — | 0.202 |
| NumPy (broadcast) | — | 11.952 | — | 0.012 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 15.396 | 1.332 | 1.093 | 1.257 |
| pandas (eager) | — | 0.367 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.015 | 0.790 | 0.224 | 0.235 |
| pandas (eager) | — | 1.006 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.288 | 1.877 | 0.252 | 0.282 |
| pandas (eager) | — | 6.555 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 0.884 | 1.690 | 0.283 | 0.420 |
| pandas (eager) | — | 5.456 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.460 | 0.753 |
| Parakeet (comprehension) | 0.460 | 0.370 |
| Parakeet (par.* combinators) | 0.491 | 0.370 |
| Parakeet (par.map) | 0.452 | 0.362 |
| Parakeet (for loop) | 0.382 | 0.352 |
| Numba (parallel) | 0.043 | 0.995 |
| Faiss (IndexFlatL2) | 0.054 | 0.004 |
| SciPy (cKDTree) | 6.486 | 0.008 |
| scikit-learn (brute) | 1.128 | 0.019 |
| PyKeOps | 0.070 | 6.117 |
| PyTorch (cdist) | 192.686 | 0.241 |
| NumPy | 8.799 | 0.016 |
| JAX jit (blocked GEMM) | 0.596 | 0.205 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.138 | 0.363 |
| Parakeet (par.nn helpers) | 1.081 | 0.241 |
| Parakeet (comprehension) | 1.126 | 0.262 |
| Parakeet (par.* combinators) | 1.112 | 0.229 |
| Parakeet (for loop) | 0.908 | 0.249 |
| Numba (parallel) | 0.091 | 1.619 |
| PyKeOps | 0.169 | 5.955 |
| SciPy (cdist) | 1.267 | 0.009 |
| PyTorch (cdist) | 184.895 | 0.205 |
| NumPy | 9.808 | 0.011 |
| JAX jit (blocked GEMM) | 1.312 | 0.102 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.525 | 0.003 |
| Parakeet (comprehension) | 1.549 | 0.002 |
| Parakeet (par.* combinators) | 1.331 | 0.002 |
| Parakeet (par.map) | 1.507 | 0.002 |
| Parakeet (for loop) | 1.352 | 0.002 |
| Numba (parallel) | 2.754 | 0.004 |
| Faiss (IndexFlatL2) | 0.756 | 0.005 |
| SciPy (cKDTree) | 12.752 | 0.016 |
| scikit-learn (brute) | 17.795 | 0.018 |
| PyKeOps | 2.222 | 0.005 |
| PyTorch (cdist) | 172.639 | 0.231 |
| NumPy | 241.018 | 0.244 |
| JAX jit (blocked GEMM) | 4.576 | 0.082 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.676 | 0.005 |
| Parakeet (par.nn helpers) | 3.698 | 0.004 |
| Parakeet (comprehension) | 3.708 | 0.004 |
| Parakeet (par.* combinators) | 3.650 | 0.004 |
| Parakeet (for loop) | 3.948 | 0.005 |
| Numba (parallel) | 3.975 | 0.005 |
| PyKeOps | 4.142 | 0.006 |
| SciPy (cdist) | 89.579 | 0.085 |
| PyTorch (cdist) | 216.990 | 0.302 |
| NumPy | 291.110 | 0.278 |
| JAX jit (blocked GEMM) | 9.321 | 0.118 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.615 | 0.422 |
| Parakeet (par.nn helpers) | 1.581 | 0.396 |
| Parakeet (par.* combinators) | 1.456 | 0.498 |
| PyTorch SDPA | 498.994 | 0.719 |
| NumPy | 6.342 | 0.023 |
| JAX jit (causal SDPA) | 3.191 | 0.105 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.298 | 0.307 |
| Parakeet (par.nn helpers) | 1.161 | 0.314 |
| Parakeet (par.* combinators) | 1.249 | 0.352 |
| PyTorch (cross_entropy) | 0.416 | 0.005 |
| NumPy | 3.574 | 0.004 |
| JAX jit (blocked logsumexp) | 3.774 | 0.168 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.587 | 0.298 |
| Parakeet (comprehension) | 0.638 | 0.298 |
| Parakeet (NumPy broadcast) | 0.575 | 0.287 |
| Parakeet (for loop) | 0.591 | 0.275 |
| Numba (parallel) | 0.138 | 2.463 |
| Numba (serial) | 0.261 | 0.379 |
| PyTorch (scatter_add) | 0.431 | 0.001 |
| NumPy | 0.683 | 0.001 |
| JAX jit (segment sum) | 0.704 | 0.099 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.7 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`69b95aa8b084`](https://github.com/iskandr/parakeet/commit/69b95aa8b084fac6ed35a3cbad2f65a905d7aad1).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.7/benchmarks)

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
| Parakeet (planned) | 0.128 | 0.572 | 0.682 | 0.580 |
| Parakeet (source order) | 0.125 | 0.631 | 0.279 | 0.168 |
| JAX jit (factored) | 0.154 | 1.063 | 0.171 | 0.112 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.083 | 0.520 | 0.483 | 0.192 |
| Parakeet (source order) | 0.697 | 0.372 | 0.377 | 0.173 |
| JAX jit (factored) | 0.164 | 0.238 | 0.142 | 0.079 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.089 | 0.471 | 0.482 | 0.196 |
| Parakeet (source order) | 0.748 | 0.848 | 0.397 | 0.180 |
| JAX jit (factored) | 0.179 | 0.617 | 0.101 | 0.061 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.185 | 1.034 | 0.990 | 0.185 |
| Parakeet (separate projections) | 0.184 | 0.892 | 1.360 | 0.173 |
| JAX jit (factored) | 0.284 | 3.302 | 3.391 | 0.068 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.087 | Not run on this backend | 0.225 | — |
| Parakeet (NVRTC) | 0.089 | Not run on this backend | 0.083 | — |
| JAX jit | 0.172 | 0.833 | 0.081 | 0.020 |
| Parakeet (CPU) | Not run on this backend | 0.133 | — | 0.242 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.266 | 3.150 | 0.728 | 0.739 |
| JAX jit (sorted segment reductions) | 0.451 | 5.483 | 0.325 | 0.417 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.954 | 1.919 | 0.327 | 0.270 |
| JAX jit (rolling hyperplane JVP) | 2.567 | 7.428 | 0.172 | 0.289 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.209 | 1.827 | 0.527 | 0.612 |
| JAX jit (rolling hyperplanes) | 2.578 | 3.313 | 0.180 | 0.282 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.707 | 1.491 | 0.414 | 0.533 |
| Parakeet (Arrow input) | 4.569 | 7.169 | 0.260 | 0.196 |
| pandas Categorical | — | 0.050 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.086 | 2.095 | 0.187 | 0.159 |
| JAX jit (static dictionary) | 0.151 | 0.318 | 0.069 | 0.091 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.138 | 1.057 | 0.368 | 0.502 |
| JAX jit (packed gather) | 0.169 | 0.822 | 0.093 | 0.099 |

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
| Parakeet | 0.314 | 1.393 | 2.011 | 0.261 |
| PyTorch matmul | 0.028 | 68.532 | 0.166 | 0.068 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.312 | 2.413 | 1.351 | 0.239 |
| PyTorch matmul | 0.043 | 7.170 | 0.001 | 0.007 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.326 | 1.968 | 1.861 | 0.241 |
| PyTorch matmul | 0.022 | 68.427 | 0.123 | 0.075 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.322 | 0.933 | 1.229 | 0.229 |
| PyTorch matmul | 0.043 | 8.161 | 0.000 | 0.008 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 3.446 | 11.728 | 0.004 | 0.424 |
| PyTorch eager | 0.311 | 14.399 | 0.001 | 0.006 |
| torch.compile | 0.308 | 0.588 | 1.203 | 2.157 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.880 | 253.860 | 9.370 | 8.697 |
| PyTorch eager | 4.284 | 68.160 | 0.005 | 0.133 |
| torch.compile | 1.880 | 41.056 | 3.702 | 5.000 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.364 | 1.633 | 2.445 | 0.848 |
| PyTorch eager | 0.044 | 0.286 | 0.130 | 0.020 |
| torch.compile | 0.080 | 0.236 | 3.267 | 4.596 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.383 | 2.039 | 2.688 | 0.787 |
| xarray with CuPy | 0.495 | — | 0.238 | — |
| xarray with NumPy | — | 3.670 | — | 0.006 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.853 | 2.321 | 0.544 | 1.743 |
| xarray with CuPy | 0.723 | — | 0.116 | — |
| xarray with NumPy | — | 9.076 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.191 | 2.974 | 0.376 | 0.309 |
| CuPy sparse | 0.461 | — | 8.268 | — |
| SciPy sparse | — | 7.939 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.295 | 1.660 | 0.427 | 0.362 |
| CuPy | 1.329 | — | 5.503 | — |
| Parakeet (Arrow batch to result) | 1.516 | 2.683 | 0.002 | 0.002 |
| NumPy | — | 0.523 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 10.296 | 15.167 | 3.070 | 0.989 |
| CuPy | 0.765 | — | 1.035 | — |
| NumPy | — | 3.863 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.394 | 0.807 | 1.380 | 1.015 |
| CuPy | 0.671 | — | 1.640 | — |
| NumPy | — | 8.401 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.317 | 1.123 | 0.541 | 0.559 |
| CuPy | 0.372 | — | 0.992 | — |
| NumPy | — | 0.720 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.144 | 0.734 | 1.157 | 0.483 |
| CuPy | 0.225 | — | 0.260 | — |
| NumPy | — | 0.475 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.309 | 1.842 | 0.695 | 0.777 |
| CuPy | 0.641 | — | 0.082 | — |
| NumPy | — | 1.282 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.148 | 0.595 | 0.813 | 0.273 |
| CuPy | 0.092 | — | 0.239 | — |
| NumPy | — | 0.366 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.224 | 0.280 | 0.188 | 0.171 |
| RDKit bulk (CPU) | 0.023 | 0.023 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.158 | 8.530 | 0.008 | 0.009 |
| RDKit parse and bulk (CPU) | 4.865 | 5.242 | 0.005 | 0.005 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.7/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.162 | 0.837 | 0.496 | 0.591 |
| JAX ragged_dot | 0.242 | 6.157 | 2.562 | 0.156 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.143 | 0.516 | 0.206 | 0.217 |
| CuPy | 0.314 | — | 0.610 | — |
| NumPy | — | 1.581 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.128 | 0.327 | 0.189 | 0.168 |
| CuPy | 0.191 | — | 0.167 | — |
| NumPy | — | 0.976 | — | 0.001 |

<!-- end measurements -->
