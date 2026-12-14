# Release benchmarks

<a id="overview"></a>

Parakeet v1.53.25 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.53.25) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.635 | 445.799 | 1.303 | 1.454 |
| Parakeet (comprehension) | 29.669 | 457.249 | 0.353 | 0.836 |
| Parakeet (par.* combinators) | 31.612 | 362.253 | 0.931 | 0.777 |
| Parakeet (par.map) | 29.638 | 445.543 | 0.340 | 0.831 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.351 | — | 0.295 | — |
| torch.compile | 18.025 | — | 7.414 | — |
| torch.compile (broadcast) | 73.556 | — | 7.128 | — |
| JAX jit | 130.526 | — | 0.424 | — |
| JAX jit (blocked GEMM) | 25.809 | 881.832 | 2.809 | 0.829 |
| Faiss (IndexFlatL2) | 16.329 | 694.887 | 0.123 | 0.769 |
| PyKeOps | 42.681 | 1,247.220 | 0.218 | 7.761 |
| Numba (parallel) | — | 1,703.484 | — | 2.877 |
| SciPy (cKDTree) | — | 2,824.014 | — | 3.015 |
| scikit-learn (brute) | — | 10,498.336 | — | 10.402 |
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
| Parakeet (NumPy style) · untiled | 7.585 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.501 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.971 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.554 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.277 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.547 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.235 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.603 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.391 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.850 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.465 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.763 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.370 | 2,493.871 | 2.258 | 3.077 |
| Parakeet (par.nn helpers) | 68.411 | 2,492.286 | 0.407 | 2.856 |
| Parakeet (comprehension) | 68.294 | 2,577.791 | 1.202 | 2.752 |
| Parakeet (par.* combinators) | 68.320 | 2,418.764 | 0.406 | 2.766 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.652 | — | 0.092 | — |
| torch.compile | 34.877 | — | 4.667 | — |
| torch.compile (broadcast) | 91.121 | — | 3.902 | — |
| JAX jit | 148.715 | — | 6.550 | — |
| JAX jit (blocked GEMM) | 49.024 | 4,324.017 | 1.636 | 5.306 |
| PyKeOps | 46.502 | 2,427.364 | 0.166 | 8.496 |
| Numba (parallel) | — | 2,359.485 | — | 4.181 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 20.063 | 578.555 | 3.231 | 1.264 |
| Parakeet (par.nn helpers) | 19.942 | 552.442 | 0.337 | 1.365 |
| Parakeet (par.* combinators) | 16.101 | 553.395 | 3.134 | 1.365 |
| CuPy | 122.907 | — | 6.273 | — |
| PyTorch SDPA | 12.772 | 110,764.043 | 0.092 | 100.050 |
| torch.compile | 12.781 | — | 0.151 | — |
| JAX jit | 22.428 | — | 3.564 | — |
| JAX jit (causal SDPA) | 22.440 | 2,008.918 | 0.657 | 2.147 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.685 | 24.958 | 0.541 | 0.319 |
| Parakeet (comprehension) | 13.422 | 28.367 | 0.461 | 0.341 |
| Parakeet (NumPy broadcast) | 13.401 | 28.755 | 0.345 | 0.336 |
| Parakeet (for loop) | 13.390 | 31.243 | 0.383 | 0.325 |
| CuPy | 26.367 | — | 1.137 | — |
| PyTorch (scatter_add) | 26.370 | 74.639 | 0.083 | 0.076 |
| torch.compile | 13.255 | — | 1.316 | — |
| JAX jit | 13.811 | — | 0.214 | — |
| JAX jit (segment sum) | 25.499 | 66.148 | 0.193 | 0.159 |
| Numba (parallel) | — | 15.338 | — | 2.718 |
| Numba (serial) | — | 43.674 | — | 0.395 |
| NumPy | — | 138.491 | — | 0.133 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 116.478 | Not run on this backend | 1.725 | — |
| Parakeet (BFS->DFS, CUDA) | 124.593 | Not run on this backend | 1.468 | — |
| XGBoost (CUDA hist, 1 tree) | 9.277 | — | 0.090 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 23.070 | — | 0.953 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 11.501 | — | 1.117 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 22.659 | — | 0.950 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 13.018 | — | 1.278 |
| scikit-learn (HistGB) | — | 68.814 | — | 0.105 |
| LightGBM (1 tree) | — | 4.546 | — | 0.036 |
| XGBoost (hist, 1 tree) | — | 3.062 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 74.845 | Not run on this backend | 0.085 | — |
| Parakeet (BFS->DFS, CUDA) | 80.986 | Not run on this backend | 0.085 | — |
| XGBoost (CUDA hist, 1 tree) | 8.083 | — | 0.010 | — |
| Parakeet (pure BFS, 1T) | Not run on this backend | 9.671 | — | 0.011 |
| Parakeet (pure BFS, multicore) | Not run on this backend | 5.753 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | Not run on this backend | 9.098 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | Not run on this backend | 5.685 | — | 0.007 |
| scikit-learn (HistGB) | — | 56.521 | — | 0.060 |
| LightGBM (1 tree) | — | 5.603 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.969 | — | 0.056 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.869 | 2,487.797 | 2.740 | 2.936 |
| Parakeet (par.nn helpers) | 37.759 | 2,707.151 | 0.296 | 2.911 |
| Parakeet (par.* combinators) | 37.520 | 2,722.879 | 0.683 | 2.966 |
| CuPy | 75.010 | — | 0.780 | — |
| PyTorch (cross_entropy) | 21.473 | 965.749 | 0.022 | 0.974 |
| torch.compile | 12.478 | — | 2.497 | — |
| JAX jit | 16.506 | — | 4.784 | — |
| JAX jit (blocked logsumexp) | 21.637 | 1,825.999 | 0.939 | 1.964 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass, and Adam update on matched model shapes, initializations, minibatches, and optimizer hyperparameters. Only idiomatic implementations are compared (functional and `nn.Module` Parakeet vs. eager PyTorch, `torch.compile`, `torch.compile` SDPA, and standard `jax.jit`).

Every parameter gradient and applied update is checked on the first minibatch against eager PyTorch FP32 using a whole-model RMS bound propagated through Adam; later losses are recorded separately. The Parakeet launch count includes both generated kernels and vendor kernels observed by the CUDA profiler. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.966 | 42.680 | 0.605 | 0.181 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.409 | 39.753 | 9.216 | 10.001 | 4.9e-08 | 1e-07 | 125 |
| Parakeet par.nn.Module FP32 | 2.451 | 35.597 | 5.804 | 8.427 | 4.4e-08 | 1.1e-07 | 102 |
| Parakeet NumPy functional TF32 | 2.387 | Not run on this backend | 11.016 | — | 7.5e-05 | — | 115 |
| Parakeet par.nn.Module TF32 | 2.080 | Not run on this backend | 8.056 | — | 7.5e-05 | — | 104 |
| torch.compile FP32 | 3.806 | 58.674 | 15.155 | 27.541 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 3.879 | — | 6.156 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.065 | — | 9.770 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.667 | 37.888 | 19.909 | 1.342 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.569 | — | 6.479 | — | 7.1e-05 | — | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 19.525 | 185.084 | 0.091 | 0.555 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 14.252 | 398.969 | 10.457 | 16.296 | 1.5e-07 | 2.1e-07 | 198 |
| Parakeet par.nn.Module FP32 | 13.461 | 353.624 | 7.759 | 16.176 | 1.6e-07 | 2.1e-07 | 179 |
| Parakeet NumPy functional TF32 | 7.231 | Not run on this backend | 10.770 | — | 7.9e-05 | — | 210 |
| Parakeet par.nn.Module TF32 | 7.490 | Not run on this backend | 8.408 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 9.541 | 170.279 | 12.994 | 13.455 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.324 | — | 9.944 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 6.779 | — | 10.045 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 13.262 | 283.614 | 35.126 | 1.361 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.357 | — | 8.640 | — | 7.7e-05 (1 outlier leaf) | — | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.942 | 1,233.672 | 0.091 | 1.597 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 56.285 | 1,732.078 | 11.363 | 28.844 | 1.6e-07 | 1.2e-07 | 275 |
| Parakeet par.nn.Module FP32 | 56.379 | 1,486.466 | 11.210 | 26.525 | 1.6e-07 | 1.3e-07 | 248 |
| Parakeet NumPy functional TF32 | 20.381 | Not run on this backend | 11.346 | — | 8.1e-05 (4 outlier leaves) | — | 293 |
| Parakeet par.nn.Module TF32 | 21.404 | Not run on this backend | 10.193 | — | 8.2e-05 (5 outlier leaves) | — | 266 |
| torch.compile FP32 | 44.226 | 1,052.670 | 16.882 | 18.286 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.309 | — | 13.814 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.855 | — | 13.356 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.825 | 1,202.470 | 33.170 | 2.649 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.346 | — | 9.660 | — | 8.1e-05 (4 outlier leaves) | — | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.53.25/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.549 | 0.708 |
| Parakeet TF32 PTX | 8.680 | 20.193 |
| Parakeet TF32 NVRTC | 7.490 | 15.527 |
| Parakeet TF32 nvcc | 7.012 | 15.604 |
| torch.compile FP32 | 10.136 | 2.806 |
| torch.compile TF32 | 6.213 | 0.801 |
| torch.compile SDPA TF32 | 6.307 | 0.758 |
| JAX jit FP32 | 12.277 | 30.805 |
| JAX jit TF32 | 7.068 | 9.360 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.331 | 2,127.790 | 0.681 | 4.080 |
| Parakeet (2D comprehension) | 24.398 | 2,177.530 | 0.364 | 2.304 |
| PyTorch (CUDA eager) | 301.501 | — | 0.410 | — |
| PyTorch (CUDA torch.compile) | 16.246 | — | 103.080 | — |
| JAX (CUDA jit) | 29.950 | — | 6.308 | — |
| Numba (parallel) | — | 1,100.877 | — | 1.970 |
| PyTorch (shifted stencil) | — | 16,925.846 | — | 16.206 |
| JAX (jit shifted stencil) | — | 2,300.592 | — | 3.173 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 32.387 | 1,290.005 | 3.045 | 2.145 |
| Parakeet (online parfor, O(N) mem) | 847.958 | 1,894.649 | 1.398 | 2.500 |
| PyTorch (CUDA eager) | 46.185 | — | 0.507 | — |
| PyTorch (CUDA torch.compile) | 16.025 | — | 30.924 | — |
| JAX (CUDA jit) | 12.377 | — | 3.912 | — |
| SciPy (cdist + logsumexp) | — | 21,764.007 | — | 23.211 |
| Numba (parallel online) | — | 1,058.775 | — | 3.104 |
| PyTorch (cdist + logsumexp) | — | 2,741.135 | — | 2.776 |
| JAX (jit + logsumexp) | — | 1,823.369 | — | 1.509 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers, so the NumPy expression and explicit parallel loop compile to virtually identical kernels on both devices.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.029 | 686.290 | 0.303 | 0.866 |
| Parakeet (NumPy vectorized) | 10.246 | 672.062 | 0.637 | 1.132 |
| PyTorch (CUDA eager) | 869.100 | — | 0.870 | — |
| JAX (CUDA jit) | 34.747 | — | 0.233 | — |
| NumPy (vectorized RK4) | — | 31,501.566 | — | 38.426 |
| Numba (parallel) | — | 640.273 | — | 1.537 |
| PyTorch (vectorized RK4) | — | 11,608.997 | — | 10.810 |
| JAX (jit + fori_loop) | — | 5,931.557 | — | 5.669 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 812.237 | 1,020.762 | 1.560 | 1.455 |
| Parakeet (par.value_and_grad) | 67.264 | 2,752.514 | 0.904 | 3.478 |
| Parakeet (closed-form grad) | 67.307 | 2,818.821 | 0.753 | 3.029 |
| PyTorch (CUDA autograd) | 35.185 | — | 0.218 | — |
| JAX (CUDA jit + value_and_grad) | 31.186 | — | 0.493 | — |
| NumPy (vectorized GD) | — | 2,185.248 | — | 2.309 |
| Numba (parallel) | — | 122.444 | — | 1.577 |
| PyTorch (autograd GD) | — | 7,862.143 | — | 7.145 |
| JAX (jit + value_and_grad) | — | 5,089.092 | — | 5.185 |
| scikit-learn (L-BFGS solver) | — | 594.062 | — | 0.558 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.372 | 19.798 | 0.355 | 0.737 |
| JAX (sorted segment sum) | 6.695 | — | 0.224 | — |
| Parakeet (comprehension) | Not run on this backend | 22.572 | — | 0.308 |
| Parakeet (loop, 1T) | Not run on this backend | 29.823 | — | 0.421 |
| SciPy (scipy.sparse CSR) | — | 61.316 | — | 0.059 |
| Numba (parallel) | — | 15.073 | — | 1.202 |
| PyTorch (sparse CSR mm) | — | 23.407 | — | 0.038 |
| JAX (jit segment_sum) | — | 166.921 | — | 0.402 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.600 | 1.610 | 0.413 | 0.310 |
| JAX (batched anti-diagonals) | 4.922 | — | 0.168 | — |
| Parakeet (loop, 1T) | Not run on this backend | 28.134 | — | 0.279 |
| Numba (parallel) | — | 0.905 | — | 1.124 |
| NumPy (anti-diagonal batched) | — | 1,052.931 | — | 1.034 |
| PyTorch (anti-diagonal batched) | — | 168.549 | — | 0.168 |
| JAX (vmap + lax.scan) | — | 59.828 | — | 0.419 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.338 | 3.051 | 0.448 | 0.300 |
| JAX (jit + lax.scan) | 3.630 | 35.795 | 0.156 | 0.252 |
| NumPy (batched vectorized) | — | 391.054 | — | 0.408 |
| Numba (parallel) | — | 2.413 | — | 1.645 |
| PyTorch (batched vectorized) | — | 77.525 | — | 0.091 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.263 | 4.145 | 0.558 | 2.353 |
| Parakeet (par.map) | 0.261 | Not run on this backend | 0.308 | — |
| Parakeet (comprehension) | 0.255 | 4.125 | 0.293 | 0.207 |
| PyTorch (torch.compile) | 0.146 | — | 3.359 | — |
| PyTorch (eager) | 0.673 | — | 0.068 | — |
| JAX (jit) | 0.397 | — | 0.201 | — |
| Parakeet (par operators) | Not run on this backend | 4.196 | — | 0.235 |
| Parakeet (loop, 1T) | Not run on this backend | 4.091 | — | 0.218 |
| NumPy (broadcast) | — | 120.546 | — | 0.188 |
| Numba (parallel) | — | 2.092 | — | 0.995 |
| Numba (1T) | — | 91.181 | — | 0.347 |
| PyTorch (CPU) | — | 1,247.398 | — | 1.365 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.181 | Not run on this backend | 0.260 | — |
| Parakeet (comprehension) | 0.189 | 3.988 | 0.282 | 0.208 |
| JAX (jit) | 4.347 | — | 0.161 | — |
| Parakeet (par operators) | Not run on this backend | 3.692 | — | 0.203 |
| Parakeet (loop, 1T) | Not run on this backend | 91.493 | — | 0.290 |
| NumPy (vectorized) | — | 1,105.870 | — | 0.744 |
| Numba (parallel) | — | 6.377 | — | 0.663 |
| Numba (1T) | — | 86.847 | — | 0.288 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 0.414 | Not run on this backend | 0.532 | — |
| Parakeet (NumPy) | 0.413 | 1.123 | 0.509 | 0.239 |
| Parakeet (comprehension) | 0.414 | 1.213 | 0.521 | 0.266 |
| PyTorch (torch.compile) | 0.503 | — | 1.413 | — |
| JAX (jit) | 0.513 | — | 1.695 | — |
| Parakeet (par operators) | Not run on this backend | 1.278 | — | 0.249 |
| Parakeet (loop, 1T) | Not run on this backend | 20.031 | — | 0.335 |
| NumPy (broadcast) | — | 1,002.069 | — | 1.012 |
| Numba (parallel) | — | 1.991 | — | 0.550 |
| PyTorch (broadcast) | — | 343.637 | — | 0.342 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.516 | 7.951 | 0.414 | 0.390 |
| Parakeet (par.parfor) | 0.511 | Not run on this backend | 0.334 | — |
| Parakeet (comprehension) | 0.705 | 16.305 | 0.471 | 0.384 |
| PyTorch (torch.compile) | 0.344 | — | 5.132 | — |
| JAX (jit) | 2.246 | — | 0.083 | — |
| Parakeet (par operators) | Not run on this backend | 12.703 | — | 0.321 |
| Parakeet (loop, 1T) | Not run on this backend | 17.762 | — | 0.298 |
| NumPy (slicing) | — | 23.822 | — | 0.029 |
| Numba (parallel) | — | 1.920 | — | 0.569 |
| PyTorch (conv2d) | — | 46.317 | — | 0.063 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.343 | Not run on this backend | 0.476 | — |
| JAX (associative_scan) | 0.996 | — | 1.920 | — |
| Parakeet (parallel scan) | Not run on this backend | 17.661 | — | 0.279 |
| Parakeet (SciPy lfilter) | Not run on this backend | 13.171 | — | 0.354 |
| Parakeet (1T) | Not run on this backend | 32.684 | — | 0.211 |
| SciPy (lfilter) | — | 65.811 | — | 0.238 |
| Numba (1T) | — | 23.293 | — | 0.160 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.534 | 14.905 | 0.970 | 0.564 |
| Parakeet (comprehension) | 1.530 | 15.133 | 0.851 | 0.561 |
| PyTorch (torch.compile) | 0.485 | — | 2.560 | — |
| JAX (jit) | 0.903 | — | 0.543 | — |
| Parakeet (loop, 1T) | Not run on this backend | 87.621 | — | 0.409 |
| NumPy (matmul + add.at) | — | 124.935 | — | 0.129 |
| Numba (parallel) | — | 9.339 | — | 3.185 |
| PyTorch (cdist + scatter) | — | 292.372 | — | 0.269 |
| scikit-learn (KMeans, 1 iter) | — | 65.177 | — | 0.108 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.53.25/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 10.430 | Not run on this backend | 0.601 | — |
| Parakeet (Biotite sequences to score) | 16.068 | 4.245 | 0.876 | 0.543 |
| Parakeet (score-only, multicore) | Not run on this backend | 0.999 | — | 0.404 |
| Parakeet (traceback, multicore) | Not run on this backend | 1.417 | — | 0.603 |
| Parakeet (traceback, 1T) | Not run on this backend | 17.833 | — | 0.630 |
| Biopython (C PairwiseAligner) | — | 15.794 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 25.335 | — | 0.027 |
| parasail (C SIMD) | — | 13.488 | — | 0.015 |
| Numba (parallel) | — | 0.407 | — | 1.357 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.082 | Not run on this backend | 0.929 | — |
| Parakeet (list[str] to result) | 4.868 | 2.071 | 0.704 | 0.400 |
| Parakeet (pandas Arrow strings to result) | 4.546 | 1.438 | 0.406 | 0.421 |
| Parakeet (Myers, multicore) | Not run on this backend | 0.786 | — | 0.851 |
| Parakeet (Myers, 1T) | Not run on this backend | 5.048 | — | 0.348 |
| Parakeet (naive DP, multicore) | Not run on this backend | 5.219 | — | 0.291 |
| edlib (C++ Myers) | — | 7.495 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.085 | — | 0.005 |
| Numba (parallel) | — | 0.167 | — | 2.613 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.326 | Not run on this backend | 1.771 | — |
| PyTorch (torch.compile float32) | 0.780 | — | 2.971 | — |
| Parakeet (tiled, multicore) | Not run on this backend | 36.733 | — | 2.086 |
| Parakeet (tiled, 1T) | Not run on this backend | 58.850 | — | 0.470 |
| Parakeet (naive loop, 1T) | Not run on this backend | 59.332 | — | 0.246 |
| RDKit (C++ BulkTanimoto) | — | 320.475 | — | 0.312 |
| Numba (parallel) | — | 1.949 | — | 0.849 |
| SciPy (cdist jaccard) | — | 7,925.220 | — | 8.049 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.886 | Not run on this backend | 5.066 | — |
| Parakeet (comprehension) | 0.920 | Not run on this backend | 5.163 | — |
| Parakeet (Biotite atoms to result) | 1.765 | Not run on this backend | 4.909 | — |
| PyTorch (batched SVD) | 1.915 | 7.784 | 0.913 | 0.024 |
| Parakeet (par.map, multicore) | Not run on this backend | 1.107 | — | 3.088 |
| Parakeet (comprehension, multicore) | Not run on this backend | 0.956 | — | 2.749 |
| Parakeet (naive loop, 1T) | Not run on this backend | 11.897 | — | 2.343 |
| NumPy (batched SVD) | — | 27.318 | — | 0.028 |
| Biotite (batched f32) | — | 27.233 | — | 0.028 |
| Parakeet (Biotite structures to result) | Not run on this backend | 2.186 | — | 2.993 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.418 | Not run on this backend | 0.309 | — |
| PyTorch (scatter_add) | 0.898 | — | 0.029 | — |
| Parakeet (scatter, multicore) | Not run on this backend | 22.652 | — | 0.400 |
| Parakeet (scatter, 1T) | Not run on this backend | 21.682 | — | 0.242 |
| Parakeet (naive loop, 1T) | Not run on this backend | 21.396 | — | 0.243 |
| NumPy (6× bincount) | — | 39.418 | — | 0.062 |
| Numba (1T) | — | 8.017 | — | 0.295 |
| Numba (parallel) | — | 105.710 | — | 3.411 |
| PyTorch (scatter) | — | 34.579 | — | 0.033 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.197 | 2.806 | 0.705 | 0.478 |
| Parakeet (par.parfor) | 0.194 | 1.469 | 0.417 | 0.355 |
| Parakeet (NumPy) | 0.381 | 8.066 | 1.662 | 2.050 |
| Parakeet (Biotite atoms to result) | 1.643 | Not run on this backend | 4.803 | — |
| PyTorch (torch.compile) | 0.114 | — | 2.080 | — |
| JAX (jit) | 0.353 | — | 0.501 | — |
| Parakeet (loop, 1T) | Not run on this backend | 12.062 | — | 0.375 |
| NumPy (broadcast) | — | 36.959 | — | 0.045 |
| Biotite (dihedral) | — | 49.679 | — | 0.059 |
| Numba (parallel) | — | 0.605 | — | 1.234 |
| PyTorch (vectorized) | — | 17.861 | — | 0.025 |
| Parakeet (Biotite backbone to result) | Not run on this backend | 9.072 | — | 5.063 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 3.895 | Not run on this backend | 0.487 | — |
| Parakeet (filter_pairs) | 3.646 | Not run on this backend | 0.563 | — |
| Parakeet (Biotite atoms to result) | 5.605 | 4.455 | 0.434 | 0.364 |
| PyTorch (cdist + nonzero) | 0.918 | — | 0.059 | — |
| Parakeet (cell list, multicore) | Not run on this backend | 1.481 | — | 0.933 |
| Parakeet (filtered comprehension) | Not run on this backend | 2.215 | — | 0.332 |
| Parakeet (par.filter_pairs) | Not run on this backend | 3.068 | — | 0.301 |
| Parakeet (loop, 1T) | Not run on this backend | 19.708 | — | 0.326 |
| SciPy (cKDTree.query_pairs) | — | 6.031 | — | 0.008 |
| Biotite (CellList) | — | 8.213 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 1.479 | — | 1.465 |
| SciPy (cdist full matrix) | — | 119.854 | — | 0.122 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 92.922 | 163.458 | 0.729 | 0.703 |
| Parakeet (FASTQ text pairs to result) | 165.473 | 180.433 | 0.766 | 0.599 |
| Parakeet (read comprehension) | Not run on this backend | 163.285 | — | 0.713 |
| Parakeet (rolling loop, 1T) | Not run on this backend | 255.901 | — | 0.696 |
| Numba (parallel rolling) | — | 567.314 | — | 4.572 |
| Biotite (KmerAlphabet) | — | 5,620.164 | — | 11.610 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.902 | Not run on this backend | 1.031 | — |
| Parakeet (list[str] to result) | 7.543 | 5.727 | 0.305 | 0.215 |
| Parakeet (packed, multicore) | Not run on this backend | 1.004 | — | 0.716 |
| Parakeet (packed, 1T) | Not run on this backend | 9.695 | — | 0.592 |
| Numba (same unitig scoring, parallel) | — | 0.518 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 16.962 | Not run on this backend | 1.019 | — |
| Parakeet (list[str] to abundance) | 69.180 | 56.962 | 1.570 | 0.890 |
| Parakeet (rolling EC + EM, multicore) | Not run on this backend | 10.898 | — | 0.783 |
| Parakeet (k-mer + EM, multicore) | Not run on this backend | 146.155 | — | 0.786 |
| Parakeet (rolling EC + EM, 1T) | Not run on this backend | 78.651 | — | 0.680 |
| Numba (parallel EC + EM) | — | 12.202 | — | 5.115 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.034 | 5.306 | 2.501 | 1.422 |
| Parakeet (par.parfor, 32T) | Not run on this backend | 4.598 | — | 2.322 |
| Parakeet (1T) | Not run on this backend | 28.480 | — | 0.036 |
| Numba (parallel, 32T) | — | 12.864 | — | 15.162 |
| isovar (openvax Python) | — | Failed (No module named 'isovar') | — | — |
| Python (pure reference) | — | 2,429.767 | — | 2.228 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.305 | 1.842 | 0.910 | 0.740 |
| Parakeet (pandas, dense keys) | 1.350 | 2.379 | 0.554 | 1.099 |
| Parakeet (SeriesGroupBy .agg) | 1.330 | 2.349 | 0.371 | 0.626 |
| Parakeet (pandas, dynamic keys) | 11.773 | 3.438 | 1.065 | 1.132 |
| Parakeet (direct pd.DataFrame) | 12.022 | 19.901 | 0.720 | 1.090 |
| pandas (eager) | — | 25.912 | — | 0.038 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 62.132 | 74.945 | 1.295 | 1.535 |
| Parakeet (direct pd.DataFrame) | 62.651 | 77.294 | 1.060 | 1.505 |
| pandas (eager) | — | 45.053 | — | 0.065 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 24.040 | 22.519 | 0.911 | 1.271 |
| Parakeet (direct pd.DataFrame) | 27.112 | 27.785 | 0.615 | 0.895 |
| pandas (eager) | — | 9.745 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.197 | 1.627 | 0.409 | 0.424 |
| Parakeet (direct pd.DataFrame) | 1.996 | 2.486 | 0.266 | 0.373 |
| pandas (eager) | — | 4.939 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.235 | 2.219 | 0.690 | 1.095 |
| Parakeet (direct pd.Series) | 8.944 | 2.974 | 0.485 | 0.667 |
| pandas (eager) | — | 25.472 | — | 0.054 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.733 | 7.070 | 0.636 | 0.768 |
| Parakeet (direct pd.Series) | 14.309 | 7.400 | 0.442 | 0.423 |
| pandas (eager) | — | 49.967 | — | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.260 | 2.371 | 0.385 | 0.584 |
| Parakeet (direct pd.Series Arrow) | 1.476 | 2.330 | 0.257 | 0.366 |
| pandas (eager, object str) | — | 20.901 | — | 0.027 |
| pandas (eager, pyarrow str) | — | 21.074 | — | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.507 | 14.271 | 0.498 | 0.787 |
| Parakeet (direct pd.Series Float64) | 12.247 | 14.418 | 0.548 | 0.435 |
| pandas (eager) | — | 26.936 | — | 0.032 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.252 | 2.585 | 0.321 | 0.405 |
| Parakeet (direct pd.DataFrame) | 1.850 | 3.458 | 0.228 | 0.319 |
| pandas (eager) | — | 21.578 | — | 0.034 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.568 | 0.280 | 0.255 | 0.237 |
| Python class + NumPy (eager) | — | 1.468 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.736 | 2.254 | 0.226 | 0.188 |
| Parakeet (Alphabet LUT) | 2.037 | 0.980 | 0.216 | 0.186 |
| Parakeet (loop) | 1.455 | Not run on this backend | 0.236 | — |
| Parakeet (loop, 1T) | Not run on this backend | 0.563 | — | 0.228 |
| NumPy (broadcast) | — | 5.893 | — | 0.007 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 19.124 | 2.152 | 1.308 | 1.466 |
| pandas (eager) | — | 0.495 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 1.155 | 1.008 | 0.284 | 0.325 |
| pandas (eager) | — | 1.172 | — | 0.003 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 1.610 | 2.337 | 0.318 | 0.412 |
| pandas (eager) | — | 4.982 | — | 0.018 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.068 | 2.415 | 0.358 | 0.461 |
| pandas (eager) | — | 6.186 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.400 | 1.101 |
| Parakeet (comprehension) | 0.356 | 0.392 |
| Parakeet (par.* combinators) | 0.365 | 0.386 |
| Parakeet (par.map) | 0.407 | 0.368 |
| Parakeet (for loop) | 0.362 | 0.412 |
| Numba (parallel) | 0.047 | 1.064 |
| Faiss (IndexFlatL2) | 0.064 | 0.003 |
| SciPy (cKDTree) | 8.120 | 0.010 |
| scikit-learn (brute) | 1.180 | 0.029 |
| PyKeOps | 0.081 | 6.670 |
| PyTorch (cdist) | 259.394 | 0.285 |
| NumPy | 9.420 | 0.025 |
| JAX jit (blocked GEMM) | 0.554 | 0.201 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.043 | 0.403 |
| Parakeet (par.nn helpers) | 1.077 | 0.288 |
| Parakeet (comprehension) | 1.018 | 0.325 |
| Parakeet (par.* combinators) | 1.100 | 0.292 |
| Parakeet (for loop) | 0.821 | 0.283 |
| Numba (parallel) | 0.174 | 1.845 |
| PyKeOps | 0.261 | 7.203 |
| SciPy (cdist) | 1.462 | 0.009 |
| PyTorch (cdist) | 268.750 | 0.234 |
| NumPy | 10.309 | 0.013 |
| JAX jit (blocked GEMM) | 1.196 | 0.165 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.456 | 0.008 |
| Parakeet (comprehension) | 1.455 | 0.003 |
| Parakeet (par.* combinators) | 1.342 | 0.003 |
| Parakeet (par.map) | 1.498 | 0.003 |
| Parakeet (for loop) | 1.327 | 0.002 |
| Numba (parallel) | 3.042 | 0.004 |
| Faiss (IndexFlatL2) | 0.950 | 0.003 |
| SciPy (cKDTree) | 16.027 | 0.027 |
| scikit-learn (brute) | 18.553 | 0.021 |
| PyKeOps | 2.592 | 0.013 |
| PyTorch (cdist) | 309.494 | 0.277 |
| NumPy | 325.482 | 0.372 |
| JAX jit (blocked GEMM) | 8.068 | 0.140 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.738 | 0.007 |
| Parakeet (par.nn helpers) | 5.447 | 0.007 |
| Parakeet (comprehension) | 6.041 | 0.007 |
| Parakeet (par.* combinators) | 5.795 | 0.007 |
| Parakeet (for loop) | 5.067 | 0.007 |
| Numba (parallel) | 5.174 | 0.005 |
| PyKeOps | 5.148 | 0.007 |
| SciPy (cdist) | 90.097 | 0.095 |
| PyTorch (cdist) | 324.692 | 0.343 |
| NumPy | 340.251 | 0.457 |
| JAX jit (blocked GEMM) | 16.642 | 0.140 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.922 | 0.930 |
| Parakeet (par.nn helpers) | 1.784 | 0.773 |
| Parakeet (par.* combinators) | 1.735 | 0.970 |
| PyTorch SDPA | 645.844 | 1.364 |
| NumPy | 6.868 | 0.025 |
| JAX jit (causal SDPA) | 3.677 | 0.130 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.151 | 0.386 |
| Parakeet (par.nn helpers) | 1.650 | 0.399 |
| Parakeet (par.* combinators) | 2.646 | 0.463 |
| PyTorch (cross_entropy) | 1.520 | 0.058 |
| NumPy | 4.763 | 0.017 |
| JAX jit (blocked logsumexp) | 5.809 | 0.188 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.595 | 0.351 |
| Parakeet (comprehension) | 0.552 | 0.357 |
| Parakeet (NumPy broadcast) | 0.636 | 0.365 |
| Parakeet (for loop) | 0.819 | 0.415 |
| Numba (parallel) | 0.119 | 3.610 |
| Numba (serial) | 0.261 | 0.420 |
| PyTorch (scatter_add) | 0.452 | 0.001 |
| NumPy | 0.715 | 0.001 |
| JAX jit (segment sum) | 1.182 | 0.125 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.53.25 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or failure appears in both its chart and table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`bd3a3b7feace`](https://github.com/iskandr/parakeet/commit/bd3a3b7feace8cdd36d2945879cd1ba21d6782db).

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
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.53.25/benchmarks)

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
| Parakeet (planned) | 0.163 | 0.701 | 0.872 | 0.682 |
| Parakeet (source order) | 0.165 | 0.671 | 0.342 | 0.219 |
| JAX jit (factored) | 0.288 | 0.937 | 0.267 | 0.148 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.110 | 0.494 | 0.596 | 0.239 |
| Parakeet (source order) | 0.853 | 0.408 | 0.455 | 0.227 |
| JAX jit (factored) | 0.248 | 0.327 | 0.206 | 0.099 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.116 | 0.549 | 0.589 | 0.251 |
| Parakeet (source order) | 0.930 | 0.858 | 0.488 | 0.252 |
| JAX jit (factored) | 0.262 | 0.774 | 0.146 | 0.093 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.226 | 1.247 | 1.252 | 0.251 |
| Parakeet (separate projections) | 0.230 | 1.341 | 1.655 | 0.233 |
| JAX jit (factored) | 0.395 | 3.665 | 4.972 | 0.078 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.121 | Not run on this backend | 0.241 | — |
| Parakeet (NVRTC) | 0.120 | Not run on this backend | 0.099 | — |
| JAX jit | 0.286 | 0.872 | 0.093 | 0.021 |
| Parakeet (CPU) | Not run on this backend | 0.587 | — | 0.405 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.358 | 4.429 | 0.931 | 0.920 |
| JAX jit (sorted segment reductions) | 0.638 | 5.820 | 0.434 | 0.468 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 2.449 | 2.157 | 0.400 | 0.311 |
| JAX jit (rolling hyperplane JVP) | 3.276 | 9.587 | 0.240 | 0.326 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.521 | 1.801 | 0.673 | 0.723 |
| JAX jit (rolling hyperplanes) | 3.738 | 3.773 | 0.261 | 0.349 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.803 | 1.821 | 0.552 | 0.640 |
| Parakeet (Arrow input) | 4.541 | 10.148 | 0.343 | 0.259 |
| pandas Categorical | — | 0.087 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.111 | 2.322 | 0.240 | 0.212 |
| JAX jit (static dictionary) | 0.274 | 0.383 | 0.102 | 0.117 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.183 | 0.997 | 0.491 | 0.580 |
| JAX jit (packed gather) | 0.325 | 0.931 | 0.129 | 0.119 |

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
| Parakeet | 0.402 | 1.646 | 2.360 | 0.287 |
| PyTorch matmul | 0.044 | 86.964 | 0.253 | 0.079 |

### float16 batched product (16 × 64 × 128 × 96)

![float16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.407 | 3.052 | 1.565 | 0.341 |
| PyTorch matmul | 0.070 | 7.894 | 0.001 | 0.009 |

### bfloat16 dense product (512 × 384 × 256)

![bfloat16 dense product (512 × 384 × 256)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.416 | 3.989 | 2.398 | 0.316 |
| PyTorch matmul | 0.035 | 82.454 | 0.171 | 0.082 |

### bfloat16 batched product (16 × 64 × 128 × 96)

![bfloat16 batched product (16 × 64 × 128 × 96)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.427 | 1.656 | 1.532 | 0.288 |
| PyTorch matmul | 0.072 | 8.730 | 0.001 | 0.009 |

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 4.131 | 3.416 | 0.005 | 0.523 |
| PyTorch eager | 0.492 | 14.544 | 0.003 | 0.006 |
| torch.compile | 0.487 | 0.533 | 1.671 | 2.548 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 9.545 | 210.025 | 7.540 | 11.443 |
| PyTorch eager | 5.972 | 43.175 | 0.007 | 0.201 |
| torch.compile | 2.541 | 32.032 | 4.884 | 5.498 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 0.442 | 1.446 | 3.258 | 1.153 |
| PyTorch eager | 0.068 | 0.412 | 0.224 | 0.038 |
| torch.compile | 0.125 | 0.331 | 5.013 | 6.311 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.469 | 2.132 | 3.305 | 0.909 |
| xarray with CuPy | 0.596 | — | 0.315 | — |
| xarray with NumPy | — | 3.630 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 4.764 | 1.752 | 0.712 | 1.882 |
| xarray with CuPy | 0.825 | — | 0.149 | — |
| xarray with NumPy | — | 9.797 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.248 | 2.534 | 0.470 | 0.343 |
| CuPy sparse | 0.611 | — | 10.862 | — |
| SciPy sparse | — | 7.275 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.378 | 1.548 | 0.520 | 0.378 |
| CuPy | 1.846 | — | 7.184 | — |
| Parakeet (Arrow batch to result) | 1.841 | 2.546 | 0.003 | 0.002 |
| NumPy | — | 0.524 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 17.532 | 18.752 | 3.873 | 1.043 |
| CuPy | 0.949 | — | 1.388 | — |
| NumPy | — | 3.818 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.110 | 0.851 | 1.990 | 1.349 |
| CuPy | 0.914 | — | 2.147 | — |
| NumPy | — | 10.560 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.400 | 1.044 | 0.685 | 0.618 |
| CuPy | 0.532 | — | 1.295 | — |
| NumPy | — | 0.758 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.203 | 0.813 | 1.677 | 0.512 |
| CuPy | 0.314 | — | 0.335 | — |
| NumPy | — | 0.558 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 1.756 | 0.876 | 0.860 |
| CuPy | 0.921 | — | 0.107 | — |
| NumPy | — | 1.438 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.199 | 0.558 | 1.017 | 0.289 |
| CuPy | 0.128 | — | 0.317 | — |
| NumPy | — | 0.409 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.282 | 0.192 | 0.239 | 0.199 |
| RDKit bulk (CPU) | 0.031 | 0.036 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.862 | 9.053 | 0.010 | 0.010 |
| RDKit parse and bulk (CPU) | 5.769 | 5.652 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.53.25/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.209 | 0.723 | 0.657 | 0.661 |
| JAX ragged_dot | 0.414 | 6.867 | 3.700 | 0.199 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.187 | 0.408 | 0.260 | 0.232 |
| CuPy | 0.436 | — | 0.766 | — |
| NumPy | — | 1.792 | — | 0.003 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.186 | 0.252 | 0.238 | 0.195 |
| CuPy | 0.269 | — | 0.211 | — |
| NumPy | — | 1.067 | — | 0.001 |

<!-- end measurements -->
