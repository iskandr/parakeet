# Release benchmarks

<a id="overview"></a>

Parakeet v1.31.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.31.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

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

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.726 | 427.784 | 0.742 | 1.128 |
| Parakeet (comprehension) | 29.739 | 430.609 | 0.615 | 0.867 |
| Parakeet (par.* combinators) | 31.826 | 414.058 | 0.614 | 0.815 |
| Parakeet (par.map) | 29.724 | 436.763 | 0.257 | 0.825 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.374 | — | 0.247 | — |
| torch.compile | 17.856 | — | 6.215 | — |
| torch.compile (broadcast) | 75.085 | — | 6.920 | — |
| JAX jit | 130.953 | — | 0.375 | — |
| JAX jit (blocked GEMM) | 24.629 | 673.867 | 2.132 | 1.137 |
| Faiss (IndexFlatL2) | 18.286 | 631.237 | 0.107 | 0.712 |
| PyKeOps | 43.003 | 1,200.481 | 0.179 | 6.575 |
| Numba (parallel) | — | 1,600.524 | — | 2.867 |
| SciPy (cKDTree) | — | 2,688.542 | — | 3.166 |
| scikit-learn (brute) | — | 10,189.767 | — | 10.203 |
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
| Parakeet (NumPy style) · untiled | 7.809 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.174 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.829 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.194 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.389 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.233 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.412 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.246 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.003 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.460 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.040 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.469 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.298 | 1,868.089 | 1.950 | 2.415 |
| Parakeet (par.nn helpers) | 68.301 | 1,867.500 | 0.367 | 2.183 |
| Parakeet (comprehension) | 68.160 | 1,435.211 | 0.992 | 1.718 |
| Parakeet (par.* combinators) | 68.300 | 1,867.569 | 0.357 | 2.190 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.834 | — | 0.091 | — |
| torch.compile | 34.864 | — | 4.021 | — |
| torch.compile (broadcast) | 92.078 | — | 3.152 | — |
| JAX jit | 148.803 | — | 6.158 | — |
| JAX jit (blocked GEMM) | 48.966 | 6,756.262 | 1.656 | 7.717 |
| PyKeOps | 46.796 | 2,411.854 | 0.150 | 7.478 |
| Numba (parallel) | — | 2,340.095 | — | 4.274 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.150 | 2,843.881 | 2.341 | 3.299 |
| Parakeet (par.nn helpers) | 27.774 | 2,899.628 | 0.373 | 3.163 |
| Parakeet (par.* combinators) | 46.449 | 5,656.053 | 2.915 | 6.848 |
| CuPy | 123.186 | — | 5.234 | — |
| PyTorch SDPA | 13.065 | 243.148 | 0.077 | 0.290 |
| torch.compile | 13.197 | — | 0.119 | — |
| JAX jit | 22.480 | — | 3.634 | — |
| JAX jit (causal SDPA) | 22.518 | 2,075.768 | 0.557 | 2.066 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.562 | 14.733 | 0.445 | 0.361 |
| Parakeet (comprehension) | 13.479 | 16.639 | 0.403 | 0.296 |
| Parakeet (NumPy broadcast) | 13.491 | 17.645 | 0.304 | 0.289 |
| Parakeet (for loop) | 13.487 | 26.975 | 0.348 | 0.319 |
| CuPy | 26.357 | — | 0.930 | — |
| PyTorch (scatter_add) | 26.496 | 61.915 | 0.076 | 0.064 |
| torch.compile | 13.226 | — | 0.970 | — |
| JAX jit | 13.233 | — | 0.170 | — |
| JAX jit (segment sum) | 25.345 | 63.705 | 0.159 | 0.163 |
| Numba (parallel) | — | 27.185 | — | 2.603 |
| Numba (serial) | — | 40.736 | — | 0.693 |
| NumPy | — | 108.506 | — | 0.110 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 93.042 | — | 1.869 | — |
| Parakeet (BFS->DFS, CUDA) | 106.228 | — | 1.481 | — |
| XGBoost (CUDA hist, 1 tree) | 7.677 | — | 0.098 | — |
| Parakeet (pure BFS, 1T) | — | 26.027 | — | 0.956 |
| Parakeet (pure BFS, multicore) | — | 16.192 | — | 0.968 |
| Parakeet (BFS->DFS, 1T) | — | 27.024 | — | 1.115 |
| Parakeet (BFS->DFS, multicore) | — | 13.793 | — | 1.167 |
| scikit-learn (HistGB) | — | 71.435 | — | 0.129 |
| LightGBM (1 tree) | — | 4.649 | — | 0.037 |
| XGBoost (hist, 1 tree) | — | 3.236 | — | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 56.875 | — | 0.055 | — |
| Parakeet (BFS->DFS, CUDA) | 55.030 | — | 0.054 | — |
| XGBoost (CUDA hist, 1 tree) | 6.834 | — | 0.008 | — |
| Parakeet (pure BFS, 1T) | — | 9.830 | — | 0.011 |
| Parakeet (pure BFS, multicore) | — | 6.444 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | — | 10.357 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | — | 6.320 | — | 0.007 |
| scikit-learn (HistGB) | — | 57.141 | — | 0.077 |
| LightGBM (1 tree) | — | 7.189 | — | 0.030 |
| XGBoost (hist, 1 tree) | — | 2.904 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.726 | 8,601.670 | 1.585 | 9.307 |
| Parakeet (par.nn helpers) | 37.703 | 8,545.799 | 0.264 | 7.875 |
| Parakeet (par.* combinators) | 86.358 | 152,643.823 | 1.557 | 154.512 |
| CuPy | 75.062 | — | 0.614 | — |
| PyTorch (cross_entropy) | 21.453 | 1,106.237 | 0.022 | 0.903 |
| torch.compile | 12.576 | — | 1.832 | — |
| JAX jit | 15.286 | — | 4.838 | — |
| JAX jit (blocked logsumexp) | 21.654 | 1,933.590 | 1.324 | 2.087 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.035 | 1.827 | 0.008 / 0.199 | 96 → 87 | 6.73e-05 |
| Medium | 4.244 | 5.493 | 0.013 / 0.344 | 178 → 149 | 6.62e-05 |
| Large | 16.358 | 17.984 | 2.443 / 0.480 | 307 → 193 | 5.59e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.848 | 42.355 | 0.623 | 0.231 | 0 | 0 | — |
| Parakeet functional FP32 | 4.794 | 50.774 | 12.863 | 11.454 | 6.4e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.432 | — | 16.690 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 8.442 | — | 7.443 | — | 7.2e-05 | — | 124 |
| Parakeet resident TF32 | 1.120 | — | 12.341 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 1.035 | — | 8.731 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.590 | — | 16.513 | — | 7.6e-05 | — | 106 |
| torch.compile FP32 | 3.154 | 13.690 | 13.823 | 27.397 | 5.4e-08 | 1e-07 | — |
| torch.compile TF32 | 3.206 | — | 5.122 | — | 6.8e-05 | — | — |
| torch.compile SDPA TF32 | 3.179 | — | 8.484 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.575 | 29.145 | 37.023 | 1.473 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.417 | — | 12.601 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.079 | 32.179 | 9.769 | 0.748 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.827 | — | 4.981 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 48.741 | — | 11.667 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.961 | 172.963 | 0.035 | 0.562 | 0 | 0 | — |
| Parakeet functional FP32 | 24.321 | 315.946 | 22.500 | 26.155 | 2.4e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.528 | — | 17.820 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.253 | — | 11.633 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.704 | — | 32.279 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.244 | — | 20.724 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.663 | — | 25.107 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.312 | 168.361 | 10.855 | 13.782 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.201 | — | 8.331 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.316 | — | 8.913 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.745 | 251.492 | 51.919 | 1.402 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.934 | — | 16.639 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.496 | 264.787 | 15.770 | 1.237 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.493 | — | 6.773 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 330.479 | — | 25.986 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.710 | 1,336.063 | 0.095 | 2.095 | 0 | 0 | — |
| Parakeet functional FP32 | 102.109 | 1,716.269 | 47.564 | 51.848 | 2.4e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 26.694 | — | 37.988 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.298 | — | 20.169 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 24.084 | — | 62.383 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 16.358 | — | 39.972 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 27.625 | — | 49.685 | — | 8.2e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.082 | 723.355 | 15.522 | 18.637 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.933 | — | 11.773 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.611 | — | 10.185 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.222 | 1,258.288 | 49.017 | 2.642 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.730 | — | 18.357 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.046 | 1,225.724 | 17.117 | 2.659 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.984 | — | 8.020 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,797.469 | — | 53.874 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.31.2/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.029 | 0.647 |
| Parakeet TF32 PTX | 9.517 | 32.243 |
| Parakeet TF32 NVRTC | 7.471 | 30.773 |
| Parakeet TF32 nvcc | 7.561 | 30.409 |
| torch.compile FP32 | 8.347 | 13.818 |
| torch.compile TF32 | 5.177 | 8.249 |
| torch.compile SDPA TF32 | 5.275 | 8.632 |
| JAX jit FP32 | 12.214 | 49.419 |
| JAX jit TF32 | 6.999 | 16.973 |
| JAX tuned (QKV + SDPA) FP32 | 10.246 | 15.451 |
| JAX tuned (QKV + SDPA) TF32 | 5.383 | 6.905 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.643 | 1,314.247 | 0.540 | 3.039 |
| Parakeet (2D comprehension) | 25.057 | 1,061.804 | 0.357 | 1.310 |
| PyTorch (CUDA eager) | 305.488 | — | 0.410 | — |
| PyTorch (CUDA torch.compile) | 16.601 | — | 108.645 | — |
| JAX (CUDA jit) | 25.961 | — | 6.007 | — |
| Numba (parallel) | — | 1,074.261 | — | 1.982 |
| PyTorch (shifted stencil) | — | 16,556.920 | — | 16.667 |
| JAX (jit shifted stencil) | — | 2,710.771 | — | 3.669 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 46.790 | 821.003 | 2.098 | 1.381 |
| Parakeet (online parfor, O(N) mem) | 1,177.424 | 1,366.857 | 1.511 | 1.664 |
| PyTorch (CUDA eager) | 47.384 | — | 0.286 | — |
| PyTorch (CUDA torch.compile) | 16.475 | — | 30.389 | — |
| JAX (CUDA jit) | 11.953 | — | 3.795 | — |
| SciPy (cdist + logsumexp) | — | 25,589.906 | — | 25.157 |
| Numba (parallel online) | — | 1,298.031 | — | 3.284 |
| PyTorch (cdist + logsumexp) | — | 3,056.405 | — | 3.309 |
| JAX (jit + logsumexp) | — | 2,008.428 | — | 1.884 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.397 | 647.322 | 0.311 | 0.877 |
| Parakeet (NumPy vectorized) | 9.714 | 641.291 | 0.523 | 1.081 |
| PyTorch (CUDA eager) | 859.553 | — | 0.860 | — |
| JAX (CUDA jit) | 34.780 | — | 0.197 | — |
| NumPy (vectorized RK4) | — | 37,888.746 | — | 46.239 |
| Numba (parallel) | — | 635.326 | — | 1.225 |
| PyTorch (vectorized RK4) | — | 3,075.597 | — | 4.761 |
| JAX (jit + fori_loop) | — | 5,030.224 | — | 5.126 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,142.800 | 1,038.902 | 1.207 | 1.432 |
| Parakeet (par.value_and_grad) | 75.917 | 3,677.534 | 0.874 | 4.029 |
| Parakeet (closed-form grad) | 74.328 | 3,598.322 | 0.791 | 4.073 |
| PyTorch (CUDA autograd) | 35.623 | — | 0.115 | — |
| JAX (CUDA jit + value_and_grad) | 30.614 | — | 0.423 | — |
| NumPy (vectorized GD) | — | 3,345.195 | — | 3.442 |
| Numba (parallel) | — | 1,100.908 | — | 2.530 |
| PyTorch (autograd GD) | — | 4,995.197 | — | 6.389 |
| JAX (jit + value_and_grad) | — | 3,022.449 | — | 3.214 |
| scikit-learn (L-BFGS solver) | — | 727.170 | — | 0.658 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.111 | 23.641 | 0.322 | 0.695 |
| JAX (sorted segment sum) | 6.844 | — | 0.173 | — |
| Parakeet (comprehension) | — | 20.810 | — | 0.329 |
| Parakeet (loop, 1T) | — | 27.530 | — | 0.333 |
| SciPy (scipy.sparse CSR) | — | 57.036 | — | 0.067 |
| Numba (parallel) | — | 39.828 | — | 1.596 |
| PyTorch (sparse CSR mm) | — | 29.607 | — | 0.099 |
| JAX (jit segment_sum) | — | 160.967 | — | 0.424 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.627 | 1.707 | 0.341 | 0.306 |
| JAX (batched anti-diagonals) | 4.044 | — | 0.156 | — |
| Parakeet (loop, 1T) | — | 30.006 | — | 0.270 |
| Numba (parallel) | — | 2.102 | — | 1.518 |
| NumPy (anti-diagonal batched) | — | 1,105.789 | — | 1.112 |
| PyTorch (anti-diagonal batched) | — | 170.370 | — | 0.222 |
| JAX (vmap + lax.scan) | — | 68.204 | — | 0.472 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.111 | 3.597 | 0.386 | 0.325 |
| JAX (jit + lax.scan) | 3.243 | 33.225 | 0.150 | 0.256 |
| NumPy (batched vectorized) | — | 453.631 | — | 0.490 |
| Numba (parallel) | — | 3.056 | — | 2.201 |
| PyTorch (batched vectorized) | — | 74.668 | — | 0.095 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.322 | 12.751 | 0.377 | 2.070 |
| Parakeet (par.map) | 0.332 | — | 0.291 | — |
| Parakeet (comprehension) | 0.281 | 15.557 | 0.264 | 0.216 |
| PyTorch (torch.compile) | 0.129 | — | 3.215 | — |
| PyTorch (eager) | 0.618 | — | 0.067 | — |
| JAX (jit) | 0.371 | — | 0.190 | — |
| Parakeet (par operators) | — | 10.429 | — | 0.229 |
| Parakeet (loop, 1T) | — | 10.166 | — | 0.221 |
| NumPy (broadcast) | — | 158.594 | — | 0.175 |
| Numba (parallel) | — | 4.659 | — | 1.118 |
| Numba (1T) | — | 86.954 | — | 0.347 |
| PyTorch (CPU) | — | 21.869 | — | 0.070 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.195 | — | 0.297 | — |
| Parakeet (comprehension) | 0.224 | 3.634 | 0.307 | 0.205 |
| JAX (jit) | 3.610 | — | 0.152 | — |
| Parakeet (par operators) | — | 3.819 | — | 0.211 |
| Parakeet (loop, 1T) | — | 89.675 | — | 0.278 |
| NumPy (vectorized) | — | 1,269.984 | — | 1.037 |
| Numba (parallel) | — | 6.978 | — | 0.646 |
| Numba (1T) | — | 84.525 | — | 0.294 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.798 | — | 0.265 | — |
| Parakeet (NumPy) | 1.998 | 21.940 | 1.835 | 0.546 |
| Parakeet (comprehension) | 7.500 | 3.725 | 1.775 | 0.263 |
| PyTorch (torch.compile) | 0.450 | — | 1.346 | — |
| JAX (jit) | 0.512 | — | 1.502 | — |
| Parakeet (par operators) | — | 2.675 | — | 0.238 |
| Parakeet (loop, 1T) | — | 60.427 | — | 0.301 |
| NumPy (broadcast) | — | 1,035.748 | — | 1.030 |
| Numba (parallel) | — | 3.848 | — | 0.554 |
| PyTorch (broadcast) | — | 101.227 | — | 0.097 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.850 | 17.871 | 0.556 | 0.403 |
| Parakeet (par.parfor) | 24.427 | — | 0.336 | — |
| Parakeet (comprehension) | 0.814 | 17.050 | 0.356 | 0.337 |
| PyTorch (torch.compile) | 0.280 | — | 5.284 | — |
| JAX (jit) | 1.813 | — | 0.076 | — |
| Parakeet (par operators) | — | 9.347 | — | 0.297 |
| Parakeet (loop, 1T) | — | 59.286 | — | 0.339 |
| NumPy (slicing) | — | 36.709 | — | 0.029 |
| Numba (parallel) | — | 9.146 | — | 0.528 |
| PyTorch (conv2d) | — | 41.994 | — | 0.081 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.351 | — | 0.280 | — |
| JAX (associative_scan) | 0.826 | — | 1.668 | — |
| Parakeet (parallel scan) | — | 16.083 | — | 0.231 |
| Parakeet (SciPy lfilter) | — | 2.784 | — | 0.252 |
| Parakeet (1T) | — | 33.446 | — | 0.222 |
| SciPy (lfilter) | — | 59.829 | — | 0.059 |
| Numba (1T) | — | 19.690 | — | 0.163 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.352 | 13.069 | 0.820 | 0.518 |
| Parakeet (comprehension) | 3.372 | 15.550 | 0.692 | 0.547 |
| PyTorch (torch.compile) | 0.483 | — | 2.151 | — |
| JAX (jit) | 0.981 | — | 0.455 | — |
| Parakeet (loop, 1T) | — | 309.680 | — | 0.792 |
| NumPy (matmul + add.at) | — | 145.138 | — | 0.140 |
| Numba (parallel) | — | 13.052 | — | 3.227 |
| PyTorch (cdist + scatter) | — | 21.105 | — | 0.044 |
| scikit-learn (KMeans, 1 iter) | — | 61.929 | — | 0.105 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.31.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.134 | — | 0.494 | — |
| Parakeet (Biotite sequences to score) | 27.013 | 4.878 | 0.700 | 0.640 |
| Parakeet (score-only, multicore) | — | 1.172 | — | 0.390 |
| Parakeet (traceback, multicore) | — | 1.475 | — | 0.618 |
| Parakeet (traceback, 1T) | — | 14.575 | — | 0.573 |
| Biopython (C PairwiseAligner) | — | 15.388 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 23.782 | — | 0.026 |
| parasail (C SIMD) | — | 12.731 | — | 0.013 |
| Numba (parallel) | — | 1.410 | — | 1.351 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.711 | — | 0.630 | — |
| Parakeet (list[str] to result) | 44.745 | 2.099 | 0.576 | 0.293 |
| Parakeet (pandas Arrow strings to result) | 44.708 | 1.711 | 0.388 | 0.289 |
| Parakeet (Myers, multicore) | — | 0.866 | — | 0.602 |
| Parakeet (Myers, 1T) | — | 4.498 | — | 0.219 |
| Parakeet (naive DP, multicore) | — | 4.295 | — | 0.266 |
| edlib (C++ Myers) | — | 7.359 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.953 | — | 0.005 |
| Numba (parallel) | — | 0.795 | — | 2.422 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.044 | — | 1.536 | — |
| PyTorch (torch.compile float32) | 0.660 | — | 3.130 | — |
| Parakeet (tiled, multicore) | — | 32.250 | — | 3.732 |
| Parakeet (tiled, 1T) | — | 56.569 | — | 0.465 |
| Parakeet (naive loop, 1T) | — | 70.970 | — | 0.264 |
| RDKit (C++ BulkTanimoto) | — | 383.360 | — | 0.379 |
| Numba (parallel) | — | 3.726 | — | 0.878 |
| SciPy (cdist jaccard) | — | 7,779.835 | — | 8.028 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.002 | — | 4.235 | — |
| Parakeet (comprehension) | 1.164 | — | 4.284 | — |
| Parakeet (Biotite atoms to result) | 1.893 | — | 4.686 | — |
| PyTorch (batched SVD) | 1.657 | 8.669 | 0.824 | 0.055 |
| Parakeet (par.map, multicore) | — | 1.831 | — | 4.490 |
| Parakeet (comprehension, multicore) | — | 1.886 | — | 4.287 |
| Parakeet (naive loop, 1T) | — | 18.809 | — | 2.674 |
| NumPy (batched SVD) | — | 31.209 | — | 0.034 |
| Biotite (batched f32) | — | 29.439 | — | 0.030 |
| Parakeet (Biotite structures to result) | — | 3.066 | — | 3.717 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.463 | — | 0.328 | — |
| PyTorch (scatter_add) | 0.772 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 26.183 | — | 0.424 |
| Parakeet (scatter, 1T) | — | 26.538 | — | 0.289 |
| Parakeet (naive loop, 1T) | — | 26.123 | — | 0.340 |
| NumPy (6× bincount) | — | 50.122 | — | 0.057 |
| Numba (1T) | — | 14.189 | — | 0.380 |
| Numba (parallel) | — | 101.304 | — | 4.015 |
| PyTorch (scatter) | — | 19.770 | — | 0.030 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.253 | 1.493 | 0.662 | 0.463 |
| Parakeet (par.parfor) | 0.287 | 1.589 | 0.396 | 0.352 |
| Parakeet (NumPy) | 0.467 | 6.509 | 2.353 | 2.181 |
| Parakeet (Biotite atoms to result) | 1.591 | — | 5.952 | — |
| PyTorch (torch.compile) | 0.102 | — | 1.936 | — |
| JAX (jit) | 0.337 | — | 0.524 | — |
| Parakeet (loop, 1T) | — | 10.729 | — | 0.344 |
| NumPy (broadcast) | — | 34.907 | — | 0.042 |
| Biotite (dihedral) | — | 46.393 | — | 0.049 |
| Numba (parallel) | — | 1.434 | — | 1.283 |
| PyTorch (vectorized) | — | 11.051 | — | 0.032 |
| Parakeet (Biotite backbone to result) | — | 7.791 | — | 5.353 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.279 | — | 0.437 | — |
| Parakeet (filter_pairs) | 1.694 | — | 0.366 | — |
| Parakeet (Biotite atoms to result) | 3.573 | 4.596 | 0.433 | 0.359 |
| PyTorch (cdist + nonzero) | 0.849 | — | 0.042 | — |
| Parakeet (cell list, multicore) | — | 1.865 | — | 0.866 |
| Parakeet (filtered comprehension) | — | 2.343 | — | 0.338 |
| Parakeet (par.filter_pairs) | — | 3.566 | — | 0.303 |
| Parakeet (loop, 1T) | — | 15.542 | — | 0.300 |
| SciPy (cKDTree.query_pairs) | — | 5.915 | — | 0.006 |
| Biotite (CellList) | — | 8.629 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 5.401 | — | 1.657 |
| SciPy (cdist full matrix) | — | 114.353 | — | 0.120 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 114.780 | 173.611 | 0.704 | 0.638 |
| Parakeet (FASTQ text pairs to result) | 154.946 | 223.691 | 0.733 | 0.654 |
| Parakeet (read comprehension) | — | 181.068 | — | 0.737 |
| Parakeet (rolling loop, 1T) | — | 258.130 | — | 0.686 |
| Numba (parallel rolling) | — | 553.386 | — | 4.079 |
| Biotite (KmerAlphabet) | — | 5,990.097 | — | 12.949 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.000 | — | 0.879 | — |
| Parakeet (list[str] to result) | 6.194 | 5.438 | 0.278 | 0.239 |
| Parakeet (packed, multicore) | — | 2.001 | — | 0.945 |
| Parakeet (packed, 1T) | — | 10.943 | — | 0.636 |
| Numba (same unitig scoring, parallel) | — | 2.170 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 6.420 | — | 0.932 | — |
| Parakeet (list[str] to abundance) | 47.979 | 67.993 | 0.940 | 0.939 |
| Parakeet (rolling EC + EM, multicore) | — | 10.481 | — | 0.820 |
| Parakeet (k-mer + EM, multicore) | — | 145.162 | — | 0.789 |
| Parakeet (rolling EC + EM, 1T) | — | 82.363 | — | 0.777 |
| salmon quant (C++ CLI, multithreaded) | — | 1,038.706 | — | 0.795 |
| Numba (parallel EC + EM) | — | 69.835 | — | 5.273 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 23.313 | 5.070 | 2.445 | 1.334 |
| Parakeet (par.parfor, 32T) | — | 4.363 | — | 1.806 |
| Parakeet (1T) | — | 25.502 | — | 0.028 |
| Numba (parallel, 32T) | — | 15.797 | — | 13.745 |
| isovar (openvax Python) | — | 15,918.100 | — | 15.988 |
| Python (pure reference) | — | 2,504.412 | — | 2.533 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.980 | 1.913 | 1.156 | 0.588 |
| Parakeet (pandas, dense keys) | 2.907 | 3.787 | 1.366 | 1.063 |
| Parakeet (SeriesGroupBy .agg) | 3.368 | 3.764 | 0.610 | 0.726 |
| Parakeet (pandas, dynamic keys) | 29.386 | 59.062 | 1.708 | 0.888 |
| Parakeet (direct pd.DataFrame) | 33.750 | 63.594 | 1.257 | 0.866 |
| pandas (eager) | — | 20.526 | — | 0.031 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 83.028 | 52.712 | 1.679 | 0.792 |
| Parakeet (direct pd.DataFrame) | 100.291 | 75.198 | 1.589 | 0.736 |
| pandas (eager) | — | 15.664 | — | 0.035 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 31.542 | 17.562 | 2.038 | 1.177 |
| Parakeet (direct pd.DataFrame) | 38.560 | 20.336 | 1.348 | 0.733 |
| pandas (eager) | — | 8.373 | — | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.596 | 2.918 | 1.294 | 0.369 |
| Parakeet (direct pd.DataFrame) | 10.825 | 8.122 | 0.371 | 0.331 |
| pandas (eager) | — | 5.009 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 17.227 | 2.595 | 0.551 | 0.648 |
| Parakeet (direct pd.Series) | 16.791 | 4.954 | 0.788 | 0.333 |
| pandas (eager) | — | 21.213 | — | 0.035 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 23.358 | 26.746 | 1.091 | 0.592 |
| Parakeet (direct pd.Series) | 28.993 | 30.100 | 0.907 | 0.412 |
| pandas (eager) | — | 26.356 | — | 0.039 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.709 | 1.988 | 0.611 | 0.485 |
| Parakeet (direct pd.Series Arrow) | 2.943 | 2.492 | 0.342 | 0.301 |
| pandas (eager, object str) | — | 17.820 | — | 0.024 |
| pandas (eager, pyarrow str) | — | 18.262 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.500 | 12.189 | 0.607 | 0.679 |
| Parakeet (direct pd.Series Float64) | 13.214 | 13.224 | 0.482 | 0.412 |
| pandas (eager) | — | 27.116 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.800 | 4.594 | 0.488 | 0.410 |
| Parakeet (direct pd.DataFrame) | 6.917 | 9.424 | 0.357 | 0.361 |
| pandas (eager) | — | 21.184 | — | 0.033 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.149 | 0.510 | 0.335 | 0.231 |
| Python class + NumPy (eager) | — | 1.466 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 2.190 | 2.351 | 0.285 | 0.189 |
| Parakeet (Alphabet LUT) | 2.304 | 1.052 | 0.274 | 0.184 |
| Parakeet (loop) | 1.794 | — | 0.298 | — |
| Parakeet (loop, 1T) | — | 0.624 | — | 0.214 |
| NumPy (broadcast) | — | 5.863 | — | 0.009 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.253 | 2.185 | 1.920 | 1.146 |
| pandas (eager) | — | 0.424 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.206 | 2.704 | 0.421 | 0.262 |
| pandas (eager) | — | 0.983 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 7.856 | 6.277 | 0.423 | 0.340 |
| pandas (eager) | — | 4.737 | — | 0.007 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 2.088 | 2.230 | 0.529 | 0.466 |
| pandas (eager) | — | 5.869 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.527 | 0.690 |
| Parakeet (comprehension) | 0.563 | 0.404 |
| Parakeet (par.* combinators) | 0.601 | 0.394 |
| Parakeet (par.map) | 0.581 | 0.391 |
| Parakeet (for loop) | 0.533 | 0.391 |
| Numba (parallel) | 0.392 | 1.173 |
| Faiss (IndexFlatL2) | 0.090 | 0.004 |
| SciPy (cKDTree) | 9.073 | 0.013 |
| scikit-learn (brute) | 1.179 | 0.022 |
| PyKeOps | 0.098 | 4.985 |
| PyTorch (cdist) | 0.420 | 0.014 |
| NumPy | 15.237 | 0.018 |
| JAX jit (blocked GEMM) | 0.700 | 0.227 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.269 | 0.463 |
| Parakeet (par.nn helpers) | 1.245 | 0.330 |
| Parakeet (comprehension) | 0.937 | 0.290 |
| Parakeet (par.* combinators) | 1.367 | 0.325 |
| Parakeet (for loop) | 3.447 | 0.316 |
| Numba (parallel) | 0.810 | 1.891 |
| PyKeOps | 0.190 | 5.008 |
| SciPy (cdist) | 1.482 | 0.008 |
| PyTorch (cdist) | 0.675 | 0.008 |
| NumPy | 16.208 | 0.016 |
| JAX jit (blocked GEMM) | 2.257 | 0.097 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.525 | 0.002 |
| Parakeet (comprehension) | 1.535 | 0.001 |
| Parakeet (par.* combinators) | 1.480 | 0.002 |
| Parakeet (par.map) | 1.498 | 0.001 |
| Parakeet (for loop) | 1.468 | 0.002 |
| Numba (parallel) | 4.670 | 0.004 |
| Faiss (IndexFlatL2) | 0.847 | 0.002 |
| SciPy (cKDTree) | 13.014 | 0.019 |
| scikit-learn (brute) | 18.416 | 0.020 |
| PyKeOps | 2.191 | 0.005 |
| PyTorch (cdist) | 1.633 | 0.015 |
| NumPy | 322.006 | 0.312 |
| JAX jit (blocked GEMM) | 5.499 | 0.149 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.085 | 0.008 |
| Parakeet (par.nn helpers) | 4.795 | 0.006 |
| Parakeet (comprehension) | 3.351 | 0.004 |
| Parakeet (par.* combinators) | 4.696 | 0.004 |
| Parakeet (for loop) | 23.367 | 0.018 |
| Numba (parallel) | 5.786 | 0.010 |
| PyKeOps | 4.270 | 0.011 |
| SciPy (cdist) | 67.788 | 0.067 |
| PyTorch (cdist) | 17.527 | 0.024 |
| NumPy | 341.948 | 0.343 |
| JAX jit (blocked GEMM) | 12.802 | 0.189 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.433 | 0.384 |
| Parakeet (par.nn helpers) | 2.512 | 0.337 |
| Parakeet (par.* combinators) | 11.031 | 1.055 |
| PyTorch SDPA | 0.428 | 0.009 |
| NumPy | 7.329 | 0.015 |
| JAX jit (causal SDPA) | 3.804 | 0.141 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.544 | 0.311 |
| Parakeet (par.nn helpers) | 2.716 | 0.333 |
| Parakeet (par.* combinators) | 46.639 | 0.314 |
| PyTorch (cross_entropy) | 0.904 | 0.006 |
| NumPy | 4.444 | 0.012 |
| JAX jit (blocked logsumexp) | 4.382 | 0.204 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.792 | 0.310 |
| Parakeet (comprehension) | 0.886 | 0.305 |
| Parakeet (NumPy broadcast) | 0.779 | 0.312 |
| Parakeet (for loop) | 0.711 | 0.298 |
| Numba (parallel) | 0.617 | 3.200 |
| Numba (serial) | 0.290 | 0.401 |
| PyTorch (scatter_add) | 0.522 | 0.002 |
| NumPy | 0.727 | 0.001 |
| JAX jit (segment sum) | 0.997 | 0.098 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.31.2 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`89f89b143330`](https://github.com/iskandr/parakeet/commit/89f89b143330c945e14af833614ccabcc83328b3).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-hQJCEoD6uRZu40l1ulP1Ys) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-U8772zLuoGkzaATpRqXj9o) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-TIG9yiUmVkLvQcPctDig5f) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-RiD3pm0OyqMTmSQvyskNPO) · [local_containers](https://modal.com/apps/iskandr/main/ap-36Gri805uItu0gkN21XVXt) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-rL2azNOIxPQXA9RVLwvlVI) · [index_networks](https://modal.com/apps/iskandr/main/ap-rmG4W8xP5Yx629sxYe3KXy) · [isovar](https://modal.com/apps/iskandr/main/ap-RsoUwNr7VDa3HMFJtpA7rM) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-4G98kcjV5huYs6lG5vd4z2) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-u1NsiBeLGAsJf5TL4afIk3) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-3oqIqknazGfonJGJV6m6iS) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-jZ8K00FkrIN14entTxMCgZ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-Td1mKcXFVwHnwyhAI6ZSdY) · [pandas](https://modal.com/apps/iskandr/main/ap-mKwG09q7F0qmQhhXfBNgeJ) · [torch_interop](https://modal.com/apps/iskandr/main/ap-7jdUnrc8JzK57dtIAiCeKz) · [nanogpt](https://modal.com/apps/iskandr/main/ap-DhIzLKW4z4WsU5q6IEza8t) · [trees](https://modal.com/apps/iskandr/main/ap-xG26OekfL2dxUu8iuTUnvf) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-HWAInhtUq77B3PxcQrALDj)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-vOzCvJnhBrrCK16XAPKv6H) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-UPw9mxGxRkx2HTXLLBCJh2) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-iqYGPFnrIoaAeGz2SKuo9m) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-Cb8KWbLVmvaJ2QtmtsINmY) · [local_containers](https://modal.com/apps/iskandr/main/ap-20RDGSX15ThQ4gVelqUqXS) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-tJs60UAMQBzC3qvsUHE7OZ) · [index_networks](https://modal.com/apps/iskandr/main/ap-TP7s8k1AjRMaqLmTR7roKb) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-l3Sq1yAg3KQfCb3PlRj2hB) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-xvvMwUBbfrEJCTXhy4cUCx) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-pYZHVgNBrGjCe5HqvZd9qo) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-B2XsyawYtpIKuAmmSLxB09) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-On5oxVbZgsRQfG5zzD3ePe) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-Q3VyIy7G4YsfrJhJgoGLeQ) · [torch_interop](https://modal.com/apps/iskandr/main/ap-mJULPPUok1RPXCQ0yHFldx) · [nanogpt](https://modal.com/apps/iskandr/main/ap-cZRrVPhgPxDJraJnBLariK) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-t9nnLBnjtfddRmqpLakLrW)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.31.2/benchmarks)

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
| Parakeet (planned) | 0.227 | 1.143 | 0.804 | 0.695 |
| Parakeet (source order) | 213.755 | 37.008 | 1.217 | 0.294 |
| JAX jit (factored) | 0.297 | 1.030 | 0.248 | 0.409 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.223 | 0.945 | 0.546 | 0.254 |
| Parakeet (source order) | 0.762 | 0.694 | 0.443 | 0.238 |
| JAX jit (factored) | 0.265 | 0.218 | 0.178 | 0.107 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.184 | 0.656 | 0.545 | 0.300 |
| Parakeet (source order) | 0.851 | 1.384 | 0.502 | 0.295 |
| JAX jit (factored) | 0.349 | 0.855 | 0.180 | 0.089 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.298 | 2.220 | 0.711 | 0.240 |
| Parakeet (separate projections) | 0.334 | 2.282 | 0.659 | 0.012 |
| JAX jit (factored) | 0.385 | 5.657 | 3.889 | 0.090 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.251 | 4.254 | 0.594 | 0.329 |
| StableHLO (JAX PJRT) | 0.397 | 0.692 | 1.090 | 0.089 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.200 | — | 0.243 | — |
| Parakeet (NVRTC) | 0.193 | — | 0.087 | — |
| JAX jit | 0.351 | 1.551 | 0.090 | 0.031 |
| Parakeet (CPU) | — | 0.629 | — | 0.307 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.377 | 2.966 | 0.680 | 0.640 |
| JAX jit (sorted segment reductions) | 0.579 | 5.444 | 0.382 | 0.474 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.782 | 2.196 | 0.326 | 0.215 |
| JAX jit (rolling hyperplane JVP) | 2.547 | 7.345 | 0.122 | 0.297 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.582 | 1.415 | 0.412 | 0.467 |
| JAX jit (rolling hyperplanes) | 2.536 | 3.837 | 0.175 | 0.353 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.872 | 1.743 | 0.397 | 0.537 |
| Parakeet (Arrow input) | 3.904 | 5.675 | 0.269 | 0.225 |
| pandas Categorical | — | 0.048 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.218 | 1.223 | 0.236 | 0.179 |
| JAX jit (static dictionary) | 0.249 | 0.341 | 0.102 | 0.098 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.314 | 1.175 | 0.391 | 0.529 |
| JAX jit (packed gather) | 0.313 | 0.880 | 0.132 | 0.262 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

In v1.31.2 the A100 module comparison checked every parameter gradient with zero host uploads and zero host downloads. An earlier candidate copied a split reduction and its scalar cotangent through host memory. Both now stay on the device. The measured launch count increased from 125 to 127.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.579 | 14.949 | 0.006 | 0.575 |
| PyTorch eager | 0.388 | 1.839 | 0.001 | 0.004 |
| torch.compile | 0.372 | 0.483 | 1.412 | 2.269 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 11.511 | 177.182 | 19.903 | 20.150 |
| PyTorch eager | 5.484 | 43.000 | 0.007 | 0.033 |
| torch.compile | 2.357 | 15.409 | 9.316 | 6.915 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.821 | 1.672 | 2.156 | 0.553 |
| PyTorch eager | 0.069 | 0.343 | 0.153 | 0.035 |
| torch.compile | 0.110 | 0.238 | 5.177 | 16.423 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.648 | 2.375 | 2.415 | 0.774 |
| xarray with CuPy | 0.594 | — | 0.357 | — |
| xarray with NumPy | — | 3.395 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.086 | 2.688 | 0.657 | 1.176 |
| xarray with CuPy | 0.776 | — | 0.124 | — |
| xarray with NumPy | — | 9.662 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.308 | 2.944 | 0.420 | 0.374 |
| CuPy sparse | 0.479 | — | 8.373 | — |
| SciPy sparse | — | 7.450 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.475 | 2.755 | 0.437 | 0.416 |
| CuPy | 1.403 | — | 5.755 | — |
| Parakeet (Arrow batch to result) | 1.835 | 3.508 | 0.003 | 0.003 |
| NumPy | — | 0.534 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.654 | 16.870 | 2.072 | 0.962 |
| CuPy | 0.708 | — | 4.753 | — |
| NumPy | — | 4.037 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.807 | 1.230 | 1.305 | 0.938 |
| CuPy | 0.730 | — | 5.753 | — |
| NumPy | — | 6.910 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.375 | 1.608 | 0.901 | 0.623 |
| CuPy | 0.412 | — | 1.015 | — |
| NumPy | — | 0.708 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.265 | 1.000 | 1.182 | 0.458 |
| CuPy | 0.243 | — | 0.266 | — |
| NumPy | — | 0.468 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.413 | 1.737 | 0.797 | 0.697 |
| CuPy | 0.702 | — | 0.086 | — |
| NumPy | — | 1.289 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 0.916 | 0.290 | 0.264 |
| CuPy | 0.098 | — | 0.356 | — |
| NumPy | — | 0.341 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.295 | 0.362 | 0.204 | 0.185 |
| RDKit bulk (CPU) | 0.023 | 0.033 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.356 | 9.200 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 4.930 | 5.527 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.31.2/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.519 | 0.695 | 0.771 | 0.480 |
| JAX ragged_dot | 0.406 | 3.922 | 5.285 | 0.160 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.411 | 0.495 | 0.361 | 0.209 |
| CuPy | 0.774 | — | 7.589 | — |
| NumPy | — | 2.005 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.429 | 0.312 | 0.329 | 0.176 |
| CuPy | 0.363 | — | 0.254 | — |
| NumPy | — | 0.650 | — | 0.001 |

<!-- end measurements -->
