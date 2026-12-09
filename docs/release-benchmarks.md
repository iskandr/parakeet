# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.3 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.3) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 31.898 | 446.904 | 0.967 | 1.700 |
| Parakeet (comprehension) | 29.514 | 456.843 | 0.274 | 0.900 |
| Parakeet (par.* combinators) | 31.416 | 382.007 | 0.727 | 0.828 |
| Parakeet (par.map) | 29.509 | 474.458 | 0.268 | 0.894 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.303 | — | 0.194 | — |
| torch.compile | 17.337 | — | 4.840 | — |
| torch.compile (broadcast) | 73.661 | — | 6.705 | — |
| JAX jit | 130.195 | — | 0.340 | — |
| JAX jit (blocked GEMM) | 24.618 | 673.803 | 2.006 | 0.893 |
| Faiss (IndexFlatL2) | 16.035 | 282.047 | 0.087 | 0.432 |
| PyKeOps | 42.605 | 1,203.484 | 0.152 | 7.636 |
| Numba (parallel) | — | 2,011.712 | — | 3.232 |
| SciPy (cKDTree) | — | 3,547.782 | — | 4.585 |
| scikit-learn (brute) | — | 10,434.863 | — | 10.770 |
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
| Parakeet (NumPy style) · untiled | 8.876 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.423 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.986 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.458 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.193 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.625 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.192 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.569 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 110.836 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.749 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.356 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.788 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.274 | 1,778.245 | 1.825 | 2.238 |
| Parakeet (par.nn helpers) | 68.254 | 1,781.206 | 0.325 | 2.031 |
| Parakeet (comprehension) | 68.249 | 1,767.284 | 0.973 | 2.068 |
| Parakeet (par.* combinators) | 68.220 | 1,761.160 | 0.309 | 2.057 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.690 | — | 0.087 | — |
| torch.compile | 34.403 | — | 3.486 | — |
| torch.compile (broadcast) | 91.410 | — | 3.035 | — |
| JAX jit | 148.537 | — | 7.886 | — |
| JAX jit (blocked GEMM) | 49.116 | 4,454.227 | 1.274 | 5.963 |
| PyKeOps | 46.427 | 2,380.475 | 0.131 | 8.511 |
| Numba (parallel) | — | 2,339.040 | — | 4.133 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 24.078 | 429.624 | 2.686 | 0.910 |
| Parakeet (par.nn helpers) | 20.051 | 511.160 | 0.246 | 0.902 |
| Parakeet (par.* combinators) | 18.076 | 431.321 | 2.808 | 1.016 |
| CuPy | 123.228 | — | 4.747 | — |
| PyTorch SDPA | 12.487 | 123,261.052 | 0.056 | 114.700 |
| torch.compile | 12.504 | — | 0.096 | — |
| JAX jit | 22.278 | — | 3.198 | — |
| JAX jit (causal SDPA) | 22.266 | 2,141.442 | 0.514 | 2.123 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.631 | 13.762 | 0.396 | 0.671 |
| Parakeet (comprehension) | 13.382 | 13.619 | 0.339 | 0.339 |
| Parakeet (NumPy broadcast) | 13.377 | 14.530 | 0.258 | 0.369 |
| Parakeet (for loop) | 13.417 | 17.514 | 0.290 | 0.371 |
| CuPy | 26.327 | — | 0.772 | — |
| PyTorch (scatter_add) | 26.318 | 65.563 | 0.064 | 0.066 |
| torch.compile | 13.204 | — | 0.894 | — |
| JAX jit | 13.020 | — | 0.153 | — |
| JAX jit (segment sum) | 25.209 | 64.067 | 0.138 | 0.176 |
| Numba (parallel) | — | 9.756 | — | 2.940 |
| Numba (serial) | — | 42.043 | — | 0.418 |
| NumPy | — | 109.891 | — | 0.111 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 106.161 | Not run on this backend | 1.410 | — |
| Parakeet (BFS->DFS, CUDA) | 112.925 | Not run on this backend | 1.117 | — |
| XGBoost (CUDA hist, 1 tree) | 5.755 | — | 0.063 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 25.528 | — | 1.209 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 16.865 | — | 1.212 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 25.059 | — | 1.013 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 14.825 | — | 1.377 |
| scikit-learn (HistGB) | — | 93.013 | — | 0.116 |
| LightGBM (1 tree) | — | 4.518 | — | 0.045 |
| XGBoost (hist, 1 tree) | — | 3.690 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 67.794 | Not run on this backend | 0.072 | — |
| Parakeet (BFS->DFS, CUDA) | 71.757 | Not run on this backend | 0.076 | — |
| XGBoost (CUDA hist, 1 tree) | 4.930 | — | 0.009 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.817 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 7.428 | — | 0.009 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 8.947 | — | 0.015 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 6.631 | — | 0.008 |
| scikit-learn (HistGB) | — | 63.675 | — | 0.075 |
| LightGBM (1 tree) | — | 7.203 | — | 0.028 |
| XGBoost (hist, 1 tree) | — | 3.745 | — | 0.021 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.533 | 2,802.514 | 1.728 | 3.118 |
| Parakeet (par.nn helpers) | 37.502 | 2,559.941 | 0.221 | 3.182 |
| Parakeet (par.* combinators) | 37.301 | 2,997.023 | 0.521 | 2.906 |
| CuPy | 75.104 | — | 0.555 | — |
| PyTorch (cross_entropy) | 19.375 | 876.487 | 0.022 | 1.017 |
| torch.compile | 11.676 | — | 1.677 | — |
| JAX jit | 14.319 | — | 4.196 | — |
| JAX jit (blocked logsumexp) | 21.332 | 1,837.744 | 0.733 | 2.458 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.673 | 30.215 | 0.405 | 0.463 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.234 | 67.400 | 8.501 | 8.250 | 5.8e-08 | 9.2e-08 | 123 |
| Parakeet par.nn.Module FP32 | 2.196 | 60.308 | 4.174 | 7.193 | 8.2e-08 | 9e-08 | 98 |
| Parakeet NumPy functional TF32 | 1.688 | Not run on this backend | 6.391 | — | 7.2e-05 | — | 109 |
| Parakeet par.nn.Module TF32 | 1.787 | Not run on this backend | 4.156 | — | 7.3e-05 | — | 98 |
| torch.compile FP32 | 2.566 | 52.000 | 11.454 | 29.651 | 5.9e-08 | 1e-07 | — |
| torch.compile TF32 | 2.554 | — | 3.956 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.677 | — | 7.120 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.795 | 30.988 | 14.868 | 1.258 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.068 | — | 4.869 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.945 | 250.375 | 0.064 | 0.786 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.203 | 772.515 | 7.900 | 15.272 | 2e-07 | 1.9e-07 | 202 |
| Parakeet par.nn.Module FP32 | 13.296 | 711.248 | 5.623 | 14.071 | 2e-07 | 2e-07 | 183 |
| Parakeet NumPy functional TF32 | 6.226 | Not run on this backend | 5.778 | — | 7.8e-05 (1 outlier leaf) | — | 202 |
| Parakeet par.nn.Module TF32 | 5.887 | Not run on this backend | 4.058 | — | 7.8e-05 (1 outlier leaf) | — | 183 |
| torch.compile FP32 | 8.382 | 347.226 | 8.301 | 14.807 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.055 | — | 6.436 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.164 | — | 6.957 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.161 | 312.645 | 22.313 | 1.416 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.886 | — | 6.880 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.849 | 1,282.572 | 0.069 | 1.724 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 54.580 | 2,948.740 | 7.620 | 27.985 | 1.8e-07 | 1.2e-07 | 295 |
| Parakeet par.nn.Module FP32 | 52.726 | 2,843.144 | 7.512 | 29.186 | 1.8e-07 | 1.2e-07 | 268 |
| Parakeet NumPy functional TF32 | 20.451 | Not run on this backend | 5.848 | — | 8.2e-05 (4 outlier leaves) | — | 289 |
| Parakeet par.nn.Module TF32 | 21.234 | Not run on this backend | 5.096 | — | 8.2e-05 (4 outlier leaves) | — | 262 |
| torch.compile FP32 | 44.230 | 1,277.588 | 11.076 | 21.598 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.251 | — | 8.913 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.854 | — | 8.035 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.242 | 1,575.339 | 23.517 | 3.299 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.203 | — | 7.352 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.3/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.098 | 0.494 |
| Parakeet TF32 PTX | 5.819 | 14.112 |
| Parakeet TF32 NVRTC | 6.054 | 11.855 |
| Parakeet TF32 nvcc | 6.769 | 11.654 |
| torch.compile FP32 | 10.079 | 1.644 |
| torch.compile TF32 | 3.798 | 0.517 |
| torch.compile SDPA TF32 | 3.869 | 0.506 |
| JAX jit FP32 | 11.006 | 22.377 |
| JAX jit TF32 | 5.324 | 6.536 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.214 | 1,457.776 | 0.486 | 3.249 |
| Parakeet (2D comprehension) | 24.469 | 1,207.197 | 0.274 | 1.469 |
| PyTorch (CUDA eager) | 301.855 | — | 0.346 | — |
| PyTorch (CUDA torch.compile) | 16.310 | — | 76.195 | — |
| JAX (CUDA jit) | 21.799 | — | 4.135 | — |
| Numba (parallel) | — | 1,226.072 | — | 2.034 |
| PyTorch (shifted stencil) | — | 18,749.890 | — | 17.554 |
| JAX (jit shifted stencil) | — | 2,433.613 | — | 3.292 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 29.568 | 979.728 | 1.933 | 1.876 |
| Parakeet (online parfor, O(N) mem) | 847.503 | 1,187.042 | 1.241 | 1.816 |
| PyTorch (CUDA eager) | 46.680 | — | 0.231 | — |
| PyTorch (CUDA torch.compile) | 16.044 | — | 18.617 | — |
| JAX (CUDA jit) | 12.389 | — | 4.084 | — |
| SciPy (cdist + logsumexp) | — | 24,929.616 | — | 25.519 |
| Numba (parallel online) | — | 1,163.822 | — | 3.357 |
| PyTorch (cdist + logsumexp) | — | 3,544.637 | — | 3.351 |
| JAX (jit + logsumexp) | — | 2,075.299 | — | 2.152 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.666 | 742.137 | 0.229 | 0.987 |
| Parakeet (NumPy vectorized) | 10.530 | 793.209 | 0.480 | 1.400 |
| PyTorch (CUDA eager) | 872.347 | — | 0.872 | — |
| JAX (CUDA jit) | 34.612 | — | 0.173 | — |
| NumPy (vectorized RK4) | — | 31,916.548 | — | 37.403 |
| Numba (parallel) | — | 671.764 | — | 1.501 |
| PyTorch (vectorized RK4) | — | 11,157.422 | — | 11.566 |
| JAX (jit + fori_loop) | — | 5,195.577 | — | 5.227 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 816.138 | 949.110 | 1.368 | 1.391 |
| Parakeet (par.value_and_grad) | 67.673 | 4,402.227 | 0.706 | 4.752 |
| Parakeet (closed-form grad) | 67.570 | 4,016.612 | 0.612 | 4.586 |
| PyTorch (CUDA autograd) | 35.325 | — | 0.117 | — |
| JAX (CUDA jit + value_and_grad) | 31.185 | — | 0.346 | — |
| NumPy (vectorized GD) | — | 3,887.752 | — | 3.813 |
| Numba (parallel) | — | 165.621 | — | 1.843 |
| PyTorch (autograd GD) | — | 6,419.217 | — | 7.181 |
| JAX (jit + value_and_grad) | — | 3,296.340 | — | 3.772 |
| scikit-learn (L-BFGS solver) | — | 898.633 | — | 0.807 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.309 | 18.692 | 0.281 | 0.781 |
| JAX (sorted segment sum) | 6.529 | — | 0.151 | — |
| Parakeet (comprehension) | Not run on this backend | 18.764 | — | 0.334 |
| Parakeet (loop, 1T) | Not run on this backend | 22.319 | — | 0.346 |
| SciPy (scipy.sparse CSR) | — | 55.774 | — | 0.058 |
| Numba (parallel) | — | 18.325 | — | 1.163 |
| PyTorch (sparse CSR mm) | — | 29.121 | — | 0.053 |
| JAX (jit segment_sum) | — | 178.205 | — | 0.469 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.143 | 1.706 | 0.324 | 0.279 |
| JAX (batched anti-diagonals) | 3.832 | — | 0.126 | — |
| Parakeet (loop, 1T) | Not run on this backend | 30.086 | — | 0.297 |
| Numba (parallel) | — | 6.000 | — | 1.226 |
| NumPy (anti-diagonal batched) | — | 1,121.066 | — | 1.082 |
| PyTorch (anti-diagonal batched) | — | 208.221 | — | 0.307 |
| JAX (vmap + lax.scan) | — | 67.043 | — | 0.430 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.700 | 3.199 | 0.349 | 0.337 |
| JAX (jit + lax.scan) | 3.619 | 41.728 | 0.131 | 0.297 |
| NumPy (batched vectorized) | — | 413.901 | — | 0.451 |
| Numba (parallel) | — | 5.273 | — | 2.202 |
| PyTorch (batched vectorized) | — | 121.607 | — | 0.109 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.172 | 4.534 | 0.396 | 2.677 |
| Parakeet (par.map) | 0.174 | Not run on this backend | 0.235 | — |
| Parakeet (comprehension) | 0.167 | 4.811 | 0.223 | 0.216 |
| PyTorch (torch.compile) | 0.126 | — | 2.522 | — |
| PyTorch (eager) | 0.663 | — | 0.054 | — |
| JAX (jit) | 0.284 | — | 0.164 | — |
| Parakeet (par operators) | Not run on this backend | 4.623 | — | 0.235 |
| Parakeet (loop, 1T) | Not run on this backend | 4.862 | — | 0.228 |
| NumPy (broadcast) | — | 113.844 | — | 0.157 |
| Numba (parallel) | — | 2.771 | — | 1.089 |
| Numba (1T) | — | 90.777 | — | 0.358 |
| PyTorch (CPU) | — | 1,483.717 | — | 1.535 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.159 | Not run on this backend | 0.198 | — |
| Parakeet (comprehension) | 0.162 | 3.989 | 0.220 | 0.208 |
| JAX (jit) | 4.348 | — | 0.103 | — |
| Parakeet (par operators) | Not run on this backend | 4.006 | — | 0.232 |
| Parakeet (loop, 1T) | Not run on this backend | 92.622 | — | 0.277 |
| NumPy (vectorized) | — | 1,231.839 | — | 0.813 |
| Numba (parallel) | — | 6.257 | — | 0.624 |
| Numba (1T) | — | 84.623 | — | 0.283 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.389 | Not run on this backend | 0.411 | — |
| Parakeet (NumPy) | 0.382 | 1.255 | 0.408 | 0.248 |
| Parakeet (comprehension) | 0.381 | 1.203 | 0.400 | 0.264 |
| PyTorch (torch.compile) | 0.478 | — | 1.005 | — |
| JAX (jit) | 0.396 | — | 1.724 | — |
| Parakeet (par operators) | Not run on this backend | 1.187 | — | 0.244 |
| Parakeet (loop, 1T) | Not run on this backend | 19.463 | — | 0.353 |
| NumPy (broadcast) | — | 1,025.710 | — | 1.009 |
| Numba (parallel) | — | 1.866 | — | 0.553 |
| PyTorch (broadcast) | — | 404.636 | — | 0.364 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.484 | 12.231 | 0.326 | 0.386 |
| Parakeet (par.parfor) | 0.458 | Not run on this backend | 0.258 | — |
| Parakeet (comprehension) | 0.641 | 26.622 | 0.359 | 0.398 |
| PyTorch (torch.compile) | 0.279 | — | 2.788 | — |
| JAX (jit) | 2.091 | — | 0.064 | — |
| Parakeet (par operators) | Not run on this backend | 17.399 | — | 0.319 |
| Parakeet (loop, 1T) | Not run on this backend | 20.170 | — | 0.290 |
| NumPy (slicing) | — | 25.107 | — | 0.028 |
| Numba (parallel) | — | 2.619 | — | 0.526 |
| PyTorch (conv2d) | — | 50.852 | — | 0.085 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.383 | Not run on this backend | 0.371 | — |
| JAX (associative_scan) | 0.772 | — | 1.343 | — |
| Parakeet (parallel scan) | Not run on this backend | 14.445 | — | 0.273 |
| Parakeet (SciPy lfilter) | Not run on this backend | 15.674 | — | 0.349 |
| Parakeet (1T) | Not run on this backend | 32.275 | — | 0.241 |
| SciPy (lfilter) | — | 63.426 | — | 0.064 |
| Numba (1T) | — | 23.584 | — | 0.156 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.498 | 19.210 | 0.696 | 0.540 |
| Parakeet (comprehension) | 1.622 | 17.410 | 0.637 | 0.611 |
| PyTorch (torch.compile) | 0.363 | — | 1.633 | — |
| JAX (jit) | 0.799 | — | 0.400 | — |
| Parakeet (loop, 1T) | Not run on this backend | 79.565 | — | 0.423 |
| NumPy (matmul + add.at) | — | 144.091 | — | 0.143 |
| Numba (parallel) | — | 10.109 | — | 3.333 |
| PyTorch (cdist + scatter) | — | 309.675 | — | 0.363 |
| scikit-learn (KMeans, 1 iter) | — | 69.883 | — | 0.104 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.3/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.372 | Not run on this backend | 0.420 | — |
| Parakeet (Biotite sequences to score) | 14.394 | 7.365 | 0.560 | 0.627 |
| Parakeet (score-only, multicore) | Not run on this backend | 1.130 | — | 0.377 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.688 | — | 0.622 |
| Parakeet (traceback, 1T) | Not run on this backend | 18.867 | — | 0.645 |
| Biopython (C PairwiseAligner) | — | 16.360 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 30.358 | — | 0.045 |
| parasail (C SIMD) | — | 14.585 | — | 0.013 |
| Numba (parallel) | — | 0.903 | — | 1.609 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.094 | Not run on this backend | 0.680 | — |
| Parakeet (list[str] to result) | 3.959 | 2.819 | 0.506 | 0.410 |
| Parakeet (pandas Arrow strings to result) | 3.797 | 1.794 | 0.294 | 0.384 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.880 | — | 0.873 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.201 | — | 0.369 |
| Parakeet (naive DP, multicore) | Not run on this backend | 5.147 | — | 0.294 |
| edlib (C++ Myers) | — | 8.673 | — | 0.011 |
| rapidfuzz (C++ SIMD) | — | 5.401 | — | 0.005 |
| Numba (parallel) | — | 0.235 | — | 3.151 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.293 | Not run on this backend | 1.363 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 2.084 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 47.998 | — | 2.815 |
| Parakeet (tiled, 1T) | Not run on this backend | 64.337 | — | 0.539 |
| Parakeet (naive loop, 1T) | Not run on this backend | 60.823 | — | 0.267 |
| RDKit (C++ BulkTanimoto) | — | 316.836 | — | 0.328 |
| Numba (parallel) | — | 2.099 | — | 0.835 |
| SciPy (cdist jaccard) | — | 7,967.746 | — | 7.866 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.775 | Not run on this backend | 3.897 | — |
| Parakeet (comprehension) | 0.807 | Not run on this backend | 3.905 | — |
| Parakeet (Biotite atoms to result) | 1.623 | Not run on this backend | 3.981 | — |
| PyTorch (batched SVD) | 1.572 | 8.691 | 0.681 | 0.089 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.564 | — | 3.766 |
| Parakeet (comprehension, multicore) | Not run on this backend | 1.079 | — | 3.307 |
| Parakeet (naive loop, 1T) | Not run on this backend | 12.856 | — | 2.755 |
| NumPy (batched SVD) | — | 30.392 | — | 0.031 |
| Biotite (batched f32) | — | 31.480 | — | 0.035 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.312 | — | 3.782 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.351 | Not run on this backend | 0.260 | — |
| PyTorch (scatter_add) | 0.822 | — | 0.030 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 32.464 | — | 0.435 |
| Parakeet (scatter, 1T) | Not run on this backend | 38.237 | — | 0.272 |
| Parakeet (naive loop, 1T) | Not run on this backend | 24.524 | — | 0.266 |
| NumPy (6× bincount) | — | 46.710 | — | 0.062 |
| Numba (1T) | — | 10.468 | — | 0.324 |
| Numba (parallel) | — | 118.987 | — | 3.870 |
| PyTorch (scatter) | — | 50.901 | — | 0.040 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.121 | 2.386 | 0.531 | 0.477 |
| Parakeet (par.parfor) | 0.117 | 1.188 | 0.336 | 0.364 |
| Parakeet (NumPy) | 0.348 | 9.677 | 1.168 | 1.477 |
| Parakeet (Biotite atoms to result) | 1.515 | Not run on this backend | 3.732 | — |
| PyTorch (torch.compile) | 0.072 | — | 1.341 | — |
| JAX (jit) | 0.235 | — | 0.324 | — |
| Parakeet (loop, 1T) | Not run on this backend | 11.686 | — | 0.709 |
| NumPy (broadcast) | — | 36.912 | — | 0.044 |
| Biotite (dihedral) | — | 45.821 | — | 0.045 |
| Numba (parallel) | — | 0.556 | — | 1.147 |
| PyTorch (vectorized) | — | 16.133 | — | 0.023 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 9.888 | — | 5.710 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.455 | Not run on this backend | 0.374 | — |
| Parakeet (filter_pairs) | 3.384 | Not run on this backend | 0.436 | — |
| Parakeet (Biotite atoms to result) | 5.074 | 4.644 | 0.349 | 0.377 |
| PyTorch (cdist + nonzero) | 0.834 | — | 0.029 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.681 | — | 1.023 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.324 | — | 0.332 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.798 | — | 0.352 |
| Parakeet (loop, 1T) | Not run on this backend | 19.620 | — | 0.336 |
| SciPy (cKDTree.query_pairs) | — | 5.968 | — | 0.006 |
| Biotite (CellList) | — | 8.427 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.935 | — | 1.489 |
| SciPy (cdist full matrix) | — | 136.980 | — | 0.134 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 72.744 | 179.620 | 0.610 | 0.690 |
| Parakeet (FASTQ text pairs to result) | 117.003 | 183.853 | 0.596 | 0.761 |
| Parakeet (read comprehension) | Not run on this backend | 213.960 | — | 0.779 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 303.408 | — | 0.795 |
| Numba (parallel rolling) | — | 601.769 | — | 4.891 |
| Biotite (KmerAlphabet) | — | 6,396.000 | — | 12.372 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.817 | Not run on this backend | 0.751 | — |
| Parakeet (list[str] to result) | 7.494 | 4.846 | 0.243 | 0.251 |
| Parakeet (packed, multicore) | Not run on this backend | 1.473 | — | 0.737 |
| Parakeet (packed, 1T) | Not run on this backend | 10.771 | — | 0.627 |
| Numba (same unitig scoring, parallel) | — | 0.525 | — | 0.013 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.559 | Not run on this backend | 0.810 | — |
| Parakeet (list[str] to abundance) | 43.189 | 71.151 | 0.987 | 1.105 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 11.084 | — | 0.854 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 157.683 | — | 0.829 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 76.632 | — | 0.720 |
| Numba (parallel EC + EM) | — | 21.507 | — | 5.718 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 18.459 | 5.238 | 1.903 | 1.276 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 6.881 | — | 2.287 |
| Parakeet (1T) | Not run on this backend | 30.495 | — | 0.041 |
| Numba (parallel, 32T) | — | 18.429 | — | 15.359 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,616.431 | — | 2.227 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.323 | 1.710 | 0.693 | 0.807 |
| Parakeet (pandas, dense keys) | 1.325 | 2.355 | 0.396 | 1.087 |
| Parakeet (SeriesGroupBy .agg) | 1.351 | 2.263 | 0.272 | 0.683 |
| Parakeet (pandas, dynamic keys) | 8.723 | 22.679 | 0.749 | 1.174 |
| Parakeet (direct pd.DataFrame) | 9.195 | 22.681 | 0.530 | 1.345 |
| pandas (eager) | — | 30.130 | — | 0.040 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 18.588 | 24.450 | 0.905 | 1.760 |
| Parakeet (direct pd.DataFrame) | 19.873 | 42.221 | 0.714 | 1.693 |
| pandas (eager) | — | 61.601 | — | 0.056 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.774 | 24.521 | 0.553 | 1.262 |
| Parakeet (direct pd.DataFrame) | 17.416 | 31.034 | 0.521 | 0.948 |
| pandas (eager) | — | 9.257 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.993 | 2.151 | 0.245 | 0.379 |
| Parakeet (direct pd.DataFrame) | 1.605 | 3.236 | 0.178 | 0.300 |
| pandas (eager) | — | 6.027 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 5.795 | 2.063 | 0.262 | 0.626 |
| Parakeet (direct pd.Series) | 6.267 | 2.192 | 0.176 | 0.290 |
| pandas (eager) | — | 21.971 | — | 0.040 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.114 | 5.799 | 0.529 | 0.542 |
| Parakeet (direct pd.Series) | 13.196 | 6.316 | 0.340 | 0.375 |
| pandas (eager) | — | 48.757 | — | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.076 | 1.983 | 0.301 | 0.501 |
| Parakeet (direct pd.Series Arrow) | 1.324 | 2.513 | 0.199 | 0.301 |
| pandas (eager, object str) | — | 19.323 | — | 0.027 |
| pandas (eager, pyarrow str) | — | 18.374 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.909 | 11.260 | 0.411 | 0.619 |
| Parakeet (direct pd.Series Float64) | 8.772 | 13.630 | 0.295 | 0.395 |
| pandas (eager) | — | 28.255 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.305 | 2.701 | 0.240 | 0.347 |
| Parakeet (direct pd.DataFrame) | 1.691 | 3.531 | 0.174 | 0.318 |
| pandas (eager) | — | 21.620 | — | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.008 | 0.318 | 0.184 | 0.235 |
| Python class + NumPy (eager) | — | 1.678 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.618 | 2.357 | 0.158 | 0.186 |
| Parakeet (Alphabet LUT) | 1.643 | 1.060 | 0.151 | 0.211 |
| Parakeet (loop) | 1.145 | Not run on this backend | 0.170 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.466 | — | 0.244 |
| NumPy (broadcast) | — | 5.799 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 14.697 | 2.147 | 1.032 | 1.409 |
| pandas (eager) | — | 0.441 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 0.990 | 1.232 | 0.212 | 0.288 |
| pandas (eager) | — | 1.206 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.507 | 2.334 | 0.240 | 0.352 |
| pandas (eager) | — | 4.679 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.046 | 1.841 | 0.270 | 0.414 |
| pandas (eager) | — | 6.044 | — | 0.009 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.422 | 0.962 |
| Parakeet (comprehension) | 0.565 | 0.436 |
| Parakeet (par.* combinators) | 0.658 | 0.455 |
| Parakeet (par.map) | 0.511 | 0.437 |
| Parakeet (for loop) | 0.451 | 0.446 |
| Numba (parallel) | 6.004 | 1.374 |
| Faiss (IndexFlatL2) | 0.087 | 0.013 |
| SciPy (cKDTree) | 11.674 | 0.055 |
| scikit-learn (brute) | 1.377 | 0.022 |
| PyKeOps | 0.109 | 7.395 |
| PyTorch (cdist) | 308.892 | 0.385 |
| NumPy | 9.641 | 0.020 |
| JAX jit (blocked GEMM) | 0.594 | 0.278 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.131 | 0.448 |
| Parakeet (par.nn helpers) | 1.969 | 0.307 |
| Parakeet (comprehension) | 1.292 | 0.360 |
| Parakeet (par.* combinators) | 1.775 | 0.317 |
| Parakeet (for loop) | 1.364 | 0.362 |
| Numba (parallel) | 0.180 | 2.216 |
| PyKeOps | 0.238 | 6.931 |
| SciPy (cdist) | 1.668 | 0.012 |
| PyTorch (cdist) | 308.336 | 0.357 |
| NumPy | 10.460 | 0.021 |
| JAX jit (blocked GEMM) | 1.851 | 0.135 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.431 | 0.003 |
| Parakeet (comprehension) | 1.320 | 0.002 |
| Parakeet (par.* combinators) | 1.393 | 0.002 |
| Parakeet (par.map) | 1.493 | 0.002 |
| Parakeet (for loop) | 1.316 | 0.002 |
| Numba (parallel) | 3.331 | 0.006 |
| Faiss (IndexFlatL2) | 1.077 | 0.010 |
| SciPy (cKDTree) | 15.392 | 0.024 |
| scikit-learn (brute) | 19.218 | 0.020 |
| PyKeOps | 2.542 | 0.011 |
| PyTorch (cdist) | 268.459 | 0.266 |
| NumPy | 287.250 | 0.262 |
| JAX jit (blocked GEMM) | 6.179 | 0.133 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.294 | 0.008 |
| Parakeet (par.nn helpers) | 4.470 | 0.005 |
| Parakeet (comprehension) | 4.932 | 0.006 |
| Parakeet (par.* combinators) | 4.497 | 0.006 |
| Parakeet (for loop) | 5.453 | 0.005 |
| Numba (parallel) | 5.181 | 0.007 |
| PyKeOps | 5.173 | 0.013 |
| SciPy (cdist) | 108.835 | 0.093 |
| PyTorch (cdist) | 352.213 | 0.331 |
| NumPy | 315.798 | 0.342 |
| JAX jit (blocked GEMM) | 12.808 | 0.163 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.206 | 0.482 |
| Parakeet (par.nn helpers) | 1.987 | 0.477 |
| Parakeet (par.* combinators) | 2.576 | 0.588 |
| PyTorch SDPA | 744.455 | 0.714 |
| NumPy | 8.044 | 0.048 |
| JAX jit (causal SDPA) | 3.350 | 0.180 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 8.650 | 0.391 |
| Parakeet (par.nn helpers) | 4.949 | 0.355 |
| Parakeet (par.* combinators) | 2.146 | 0.404 |
| PyTorch (cross_entropy) | 0.579 | 0.077 |
| NumPy | 4.142 | 0.019 |
| JAX jit (blocked logsumexp) | 5.802 | 0.191 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 1.212 | 0.376 |
| Parakeet (comprehension) | 1.297 | 0.336 |
| Parakeet (NumPy broadcast) | 1.026 | 0.361 |
| Parakeet (for loop) | 0.987 | 0.656 |
| Numba (parallel) | 0.129 | 2.759 |
| Numba (serial) | 0.282 | 0.377 |
| PyTorch (scatter_add) | 0.519 | 0.004 |
| NumPy | 0.763 | 0.001 |
| JAX jit (segment sum) | 1.062 | 0.112 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.3 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`f0de32616515`](https://github.com/iskandr/parakeet/commit/f0de32616515b5a1e4bedcdb42d56e9394134dd0).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.3/benchmarks)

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
| Parakeet (planned) | 0.125 | 0.717 | 0.664 | 0.670 |
| Parakeet (source order) | 0.125 | 0.808 | 0.269 | 0.220 |
| JAX jit (factored) | 0.193 | 0.770 | 0.170 | 0.151 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.078 | 0.449 | 0.472 | 0.238 |
| Parakeet (source order) | 0.821 | 0.425 | 0.356 | 0.214 |
| JAX jit (factored) | 0.203 | 0.154 | 0.169 | 0.096 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.078 | 0.489 | 0.465 | 0.233 |
| Parakeet (source order) | 0.898 | 0.958 | 0.388 | 0.251 |
| JAX jit (factored) | 0.207 | 0.690 | 0.149 | 0.076 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.207 | 1.823 | 0.921 | 0.220 |
| Parakeet (separate projections) | 0.207 | 1.781 | 1.258 | 0.235 |
| JAX jit (factored) | 0.359 | 3.724 | 3.393 | 0.093 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.077 | Not run on this backend | 0.192 | — |
| Parakeet (NVRTC) | 0.077 | Not run on this backend | 0.075 | — |
| JAX jit | 0.205 | 0.760 | 0.076 | 0.019 |
| Parakeet (CPU) | Not run on this backend | 0.191 | — | 0.278 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.262 | 4.057 | 0.695 | 0.894 |
| JAX jit (sorted segment reductions) | 0.478 | 6.888 | 0.329 | 0.543 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.379 | 2.486 | 0.307 | 0.345 |
| JAX jit (rolling hyperplane JVP) | 3.147 | 9.283 | 0.163 | 0.383 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.468 | 1.684 | 0.509 | 0.816 |
| JAX jit (rolling hyperplanes) | 2.813 | 3.985 | 0.184 | 0.375 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.782 | 1.575 | 0.454 | 0.780 |
| Parakeet (Arrow input) | 4.792 | 11.905 | 0.209 | 0.269 |
| pandas Categorical | — | 0.107 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.078 | 2.899 | 0.182 | 0.227 |
| JAX jit (static dictionary) | 0.193 | 0.395 | 0.073 | 0.146 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.113 | 1.039 | 0.364 | 0.715 |
| JAX jit (packed gather) | 0.209 | 1.577 | 0.091 | 0.141 |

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
| Parakeet | 0.260 | 2.932 | 1.909 | 0.332 |
| PyTorch matmul | 0.027 | 75.555 | 0.163 | 0.079 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 3.170 | 1.286 | 0.297 |
| PyTorch matmul | 0.028 | 7.467 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 1.726 | 1.757 | 0.276 |
| PyTorch matmul | 0.023 | 78.336 | 0.119 | 0.081 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.269 | 1.375 | 1.159 | 0.318 |
| PyTorch matmul | 0.028 | 8.816 | 0.001 | 0.013 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.046 | 11.836 | 0.005 | 0.508 |
| PyTorch eager | 0.233 | 15.404 | 0.001 | 0.006 |
| torch.compile | 0.223 | 0.781 | 1.139 | 2.732 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 8.116 | 262.729 | 7.664 | 12.143 |
| PyTorch eager | 3.526 | 123.586 | 0.004 | 0.333 |
| torch.compile | 1.688 | 77.957 | 3.381 | 6.597 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.286 | 2.240 | 2.066 | 1.045 |
| PyTorch eager | 0.048 | 33.963 | 0.082 | 0.088 |
| torch.compile | 0.056 | 0.350 | 2.736 | 7.596 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.731 | 2.308 | 2.663 | 1.329 |
| xarray with CuPy | 0.365 | — | 0.237 | — |
| xarray with NumPy | — | 3.927 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 3.765 | 2.807 | 0.525 | 2.362 |
| xarray with CuPy | 0.640 | — | 0.106 | — |
| xarray with NumPy | — | 10.309 | — | 0.028 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.192 | 3.126 | 0.368 | 0.398 |
| CuPy sparse | 0.389 | — | 7.538 | — |
| SciPy sparse | — | 7.459 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.314 | 1.711 | 0.407 | 0.393 |
| CuPy | 1.052 | — | 5.033 | — |
| Parakeet (Arrow batch to result) | 1.449 | 3.099 | 0.003 | 0.003 |
| NumPy | — | 0.643 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 11.036 | 23.172 | 3.051 | 1.179 |
| CuPy | 0.611 | — | 0.916 | — |
| NumPy | — | 4.674 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.465 | 0.959 | 1.324 | 1.254 |
| CuPy | 0.528 | — | 1.512 | — |
| NumPy | — | 12.714 | — | 0.011 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.278 | 1.187 | 0.513 | 0.670 |
| CuPy | 0.268 | — | 0.916 | — |
| NumPy | — | 0.972 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.117 | 1.135 | 1.078 | 0.552 |
| CuPy | 0.167 | — | 0.237 | — |
| NumPy | — | 0.635 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 2.064 | 0.669 | 0.926 |
| CuPy | 0.459 | — | 0.076 | — |
| NumPy | — | 3.470 | — | 0.004 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.120 | 0.502 | 0.846 | 0.352 |
| CuPy | 0.065 | — | 0.234 | — |
| NumPy | — | 0.795 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.172 | 0.241 | 0.183 | 0.221 |
| RDKit bulk (CPU) | 0.021 | 0.049 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.361 | 10.825 | 0.008 | 0.014 |
| RDKit parse and bulk (CPU) | 4.104 | 6.411 | 0.004 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.3/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.119 | 2.654 | 0.504 | 0.809 |
| JAX ragged_dot | 0.268 | 6.904 | 2.324 | 0.245 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.129 | 0.778 | 0.196 | 0.279 |
| CuPy | 0.234 | — | 0.522 | — |
| NumPy | — | 2.170 | — | 0.005 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.101 | 0.316 | 0.178 | 0.227 |
| CuPy | 0.139 | — | 0.161 | — |
| NumPy | — | 1.045 | — | 0.001 |

<!-- end measurements -->
