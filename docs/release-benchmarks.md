# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.7 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.7) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.527 | 502.553 | 0.861 | 1.375 |
| Parakeet (comprehension) | 29.544 | 454.891 | 0.727 | 0.980 |
| Parakeet (par.* combinators) | 31.548 | 436.222 | 0.721 | 0.847 |
| Parakeet (par.map) | 29.560 | 512.227 | 0.293 | 0.855 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.411 | — | 0.297 | — |
| torch.compile | 17.328 | — | 7.591 | — |
| torch.compile (broadcast) | 73.452 | — | 7.074 | — |
| JAX jit | 130.172 | — | 0.427 | — |
| JAX jit (blocked GEMM) | 27.760 | 1,181.804 | 2.364 | 1.281 |
| Faiss (IndexFlatL2) | 16.081 | 1,091.074 | 0.131 | 1.428 |
| PyKeOps | 43.202 | 1,307.808 | 0.194 | 7.047 |
| Numba (parallel) | — | 1,635.481 | — | 3.181 |
| SciPy (cKDTree) | — | 2,733.258 | — | 3.360 |
| scikit-learn (brute) | — | 10,891.941 | — | 10.490 |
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
| Parakeet (NumPy style) · untiled | 7.910 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.169 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.925 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.191 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.235 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.251 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.234 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.267 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.350 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.702 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.416 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.515 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.254 | 1,919.478 | 2.324 | 2.796 |
| Parakeet (par.nn helpers) | 68.411 | 1,924.612 | 0.404 | 2.291 |
| Parakeet (comprehension) | 67.993 | 1,754.398 | 1.182 | 1.699 |
| Parakeet (par.* combinators) | 68.503 | 1,888.877 | 0.408 | 2.294 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.669 | — | 0.096 | — |
| torch.compile | 34.510 | — | 4.678 | — |
| torch.compile (broadcast) | 90.723 | — | 3.646 | — |
| JAX jit | 148.071 | — | 6.792 | — |
| JAX jit (blocked GEMM) | 48.791 | 4,589.025 | 1.787 | 6.568 |
| PyKeOps | 46.453 | 2,375.861 | 0.166 | 7.286 |
| Numba (parallel) | — | 2,547.551 | — | 4.663 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.689 | 3,223.593 | 2.789 | 3.592 |
| Parakeet (par.nn helpers) | 27.712 | 3,114.498 | 0.426 | 3.304 |
| Parakeet (par.* combinators) | 46.425 | 5,658.239 | 3.509 | 6.751 |
| CuPy | 122.717 | — | 6.459 | — |
| PyTorch SDPA | 12.607 | 239.304 | 0.090 | 0.231 |
| torch.compile | 12.643 | — | 0.134 | — |
| JAX jit | 22.491 | — | 3.710 | — |
| JAX jit (causal SDPA) | 22.429 | 1,957.224 | 0.625 | 2.288 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 14.497 | 18.056 | 0.525 | 0.361 |
| Parakeet (comprehension) | 11.648 | 18.107 | 0.467 | 0.352 |
| Parakeet (NumPy broadcast) | 11.644 | 17.128 | 0.358 | 0.316 |
| Parakeet (for loop) | 11.640 | 14.582 | 0.392 | 0.305 |
| CuPy | 22.713 | — | 1.102 | — |
| PyTorch (scatter_add) | 22.746 | 62.408 | 0.072 | 0.062 |
| torch.compile | 11.413 | — | 1.128 | — |
| JAX jit | 12.336 | — | 0.191 | — |
| JAX jit (segment sum) | 21.683 | 63.789 | 0.178 | 0.140 |
| Numba (parallel) | — | 14.568 | — | 2.526 |
| Numba (serial) | — | 40.900 | — | 0.670 |
| NumPy | — | 106.219 | — | 0.117 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 92.535 | — | 1.742 | — |
| Parakeet (BFS->DFS, CUDA) | 94.234 | — | 1.402 | — |
| XGBoost (CUDA hist, 1 tree) | 8.149 | — | 0.089 | — |
| Parakeet (pure BFS, 1T) | — | 25.497 | — | 1.056 |
| Parakeet (pure BFS, multicore) | — | 17.329 | — | 1.021 |
| Parakeet (BFS->DFS, 1T) | — | 26.757 | — | 1.172 |
| Parakeet (BFS->DFS, multicore) | — | 13.926 | — | 1.219 |
| scikit-learn (HistGB) | — | 75.382 | — | 0.131 |
| LightGBM (1 tree) | — | 4.462 | — | 0.038 |
| XGBoost (hist, 1 tree) | — | 3.114 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 53.648 | — | 0.053 | — |
| Parakeet (BFS->DFS, CUDA) | 53.117 | — | 0.053 | — |
| XGBoost (CUDA hist, 1 tree) | 6.030 | — | 0.023 | — |
| Parakeet (pure BFS, 1T) | — | 10.903 | — | 0.011 |
| Parakeet (pure BFS, multicore) | — | 7.181 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | — | 11.515 | — | 0.012 |
| Parakeet (BFS->DFS, multicore) | — | 6.967 | — | 0.008 |
| scikit-learn (HistGB) | — | 59.572 | — | 0.078 |
| LightGBM (1 tree) | — | 6.721 | — | 0.034 |
| XGBoost (hist, 1 tree) | — | 3.040 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.568 | 12,050.692 | 1.867 | 11.122 |
| Parakeet (par.nn helpers) | 37.591 | 10,171.045 | 0.296 | 10.974 |
| Parakeet (par.* combinators) | 86.507 | 153,765.328 | 1.819 | 155.314 |
| CuPy | 74.967 | — | 0.746 | — |
| PyTorch (cross_entropy) | 19.429 | 842.527 | 0.022 | 0.894 |
| torch.compile | 12.300 | — | 2.125 | — |
| JAX jit | 16.176 | — | 5.204 | — |
| JAX jit (blocked logsumexp) | 21.518 | 1,952.046 | 1.359 | 2.199 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.053 | 1.468 | 0.078 / 0.112 | 96 → 87 | 6.83e-05 |
| Medium | 4.487 | 5.696 | 0.046 / 0.286 | 178 → 149 | 6.58e-05 |
| Large | 14.349 | 17.536 | 2.514 / 1.591 | 307 → 193 | 5.62e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.127 | 25.052 | 0.794 | 0.064 | 0 | 0 | — |
| Parakeet functional FP32 | 5.511 | 30.024 | 16.664 | 6.541 | 1.1e-07 | 6.2e-08 | 76 |
| Parakeet functional TF32 | 4.430 | — | 27.121 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 9.042 | — | 8.670 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 1.170 | — | 15.313 | — | 7.3e-05 | — | 89 |
| Parakeet tuned TF32 | 1.053 | — | 9.955 | — | 7.5e-05 | — | 87 |
| Parakeet nn.Module TF32 | 6.181 | — | 24.296 | — | 7.6e-05 | — | 106 |
| torch.compile FP32 | 4.439 | 8.116 | 16.458 | 16.954 | 6.8e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.241 | — | 6.022 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.598 | — | 10.374 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.490 | 24.567 | 46.302 | 0.907 | 1.2e-07 | 9.1e-08 | — |
| JAX jit TF32 | 2.183 | — | 15.900 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.391 | 22.032 | 11.542 | 0.532 | 1.2e-07 | 9.2e-08 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.468 | — | 6.245 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 36.564 | — | 7.236 | — | 5.9e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 20.265 | 74.756 | 0.040 | 0.241 | 0 | 0 | — |
| Parakeet functional FP32 | 25.536 | 221.911 | 24.513 | 15.159 | 2.3e-07 | 1.9e-07 | 137 |
| Parakeet functional TF32 | 9.874 | — | 19.846 | — | 7.9e-05 | — | 161 |
| Parakeet packed TF32 | 49.125 | — | 13.802 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 6.306 | — | 35.643 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.487 | — | 24.242 | — | 7.8e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 12.539 | — | 27.905 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 8.752 | 48.731 | 12.607 | 7.368 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 6.732 | — | 10.108 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.588 | — | 10.678 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.971 | 155.948 | 64.997 | 0.824 | 1.7e-07 | 1.7e-07 | — |
| JAX jit TF32 | 7.245 | — | 21.703 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.920 | 170.386 | 19.043 | 0.813 | 1.7e-07 | 1.9e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.696 | — | 8.518 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 244.512 | — | 16.488 | — | 2.1e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.391 | 373.625 | 0.180 | 0.825 | 0 | 0 | — |
| Parakeet functional FP32 | 104.935 | 808.676 | 53.667 | 29.938 | 2.5e-07 | 1.5e-07 | 198 |
| Parakeet functional TF32 | 25.671 | — | 43.403 | — | 8.2e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 151.434 | — | 24.701 | — | 8.1e-05 (4 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 24.059 | — | 67.571 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 14.349 | — | 44.308 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 30.008 | — | 58.787 | — | 8.1e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.866 | 235.200 | 18.847 | 9.931 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.075 | — | 13.670 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.147 | — | 12.388 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.644 | 580.683 | 64.370 | 1.430 | 1.9e-07 | 1.6e-07 | — |
| JAX jit TF32 | 20.907 | — | 22.521 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.301 | 639.410 | 21.150 | 1.506 | 2e-07 | 1.6e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.536 | — | 10.226 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 843.649 | — | 34.249 | — | 1.4e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.7/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.726 | 0.511 |
| Parakeet TF32 PTX | 7.214 | 28.271 |
| Parakeet TF32 NVRTC | 6.902 | 26.051 |
| Parakeet TF32 nvcc | 6.944 | 25.836 |
| torch.compile FP32 | 8.249 | 11.886 |
| torch.compile TF32 | 4.675 | 7.063 |
| torch.compile SDPA TF32 | 4.835 | 7.419 |
| JAX jit FP32 | 9.349 | 50.158 |
| JAX jit TF32 | 4.831 | 16.352 |
| JAX tuned (QKV + SDPA) FP32 | 8.320 | 14.470 |
| JAX tuned (QKV + SDPA) TF32 | 4.275 | 6.395 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.738 | 908.568 | 0.593 | 2.570 |
| Parakeet (2D comprehension) | 26.135 | 831.291 | 0.423 | 1.032 |
| PyTorch (CUDA eager) | 301.719 | — | 0.426 | — |
| PyTorch (CUDA torch.compile) | 16.331 | — | 126.113 | — |
| JAX (CUDA jit) | 29.382 | — | 6.510 | — |
| Numba (parallel) | — | 755.849 | — | 1.462 |
| PyTorch (shifted stencil) | — | 15,433.676 | — | 15.121 |
| JAX (jit shifted stencil) | — | 3,050.741 | — | 3.790 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 75.128 | 993.616 | 3.068 | 1.329 |
| Parakeet (online parfor, O(N) mem) | 1,175.012 | 924.857 | 1.566 | 1.097 |
| PyTorch (CUDA eager) | 46.715 | — | 0.637 | — |
| PyTorch (CUDA torch.compile) | 16.289 | — | 27.947 | — |
| JAX (CUDA jit) | 12.518 | — | 5.207 | — |
| SciPy (cdist + logsumexp) | — | 25,108.536 | — | 24.683 |
| Numba (parallel online) | — | 1,027.801 | — | 2.459 |
| PyTorch (cdist + logsumexp) | — | 3,073.682 | — | 2.723 |
| JAX (jit + logsumexp) | — | 522.293 | — | 0.583 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.742 | 468.665 | 0.503 | 0.672 |
| Parakeet (NumPy vectorized) | 9.868 | 465.300 | 0.565 | 0.745 |
| PyTorch (CUDA eager) | 872.260 | — | 0.880 | — |
| JAX (CUDA jit) | 34.734 | — | 0.208 | — |
| NumPy (vectorized RK4) | — | 63,929.399 | — | 72.420 |
| Numba (parallel) | — | 455.848 | — | 0.866 |
| PyTorch (vectorized RK4) | — | 5,058.482 | — | 5.494 |
| JAX (jit + fori_loop) | — | 4,825.912 | — | 5.285 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,215.021 | 324.665 | 1.488 | 0.575 |
| Parakeet (par.value_and_grad) | 77.089 | 1,012.214 | 1.187 | 1.331 |
| Parakeet (closed-form grad) | 74.776 | 1,002.967 | 0.903 | 1.214 |
| PyTorch (CUDA autograd) | 35.661 | — | 0.416 | — |
| JAX (CUDA jit + value_and_grad) | 31.271 | — | 0.523 | — |
| NumPy (vectorized GD) | — | 525.672 | — | 0.528 |
| Numba (parallel) | — | 330.704 | — | 1.357 |
| PyTorch (autograd GD) | — | 270.369 | — | 0.414 |
| JAX (jit + value_and_grad) | — | 2,201.024 | — | 2.286 |
| scikit-learn (L-BFGS solver) | — | 165.249 | — | 0.260 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.604 | 22.155 | 0.391 | 0.567 |
| JAX (sorted segment sum) | 6.815 | — | 0.239 | — |
| Parakeet (comprehension) | — | 18.772 | — | 0.223 |
| Parakeet (loop, 1T) | — | 21.043 | — | 0.237 |
| SciPy (scipy.sparse CSR) | — | 45.153 | — | 0.047 |
| Numba (parallel) | — | 21.792 | — | 1.179 |
| PyTorch (sparse CSR mm) | — | 13.798 | — | 0.046 |
| JAX (jit segment_sum) | — | 121.901 | — | 0.246 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.888 | 3.764 | 0.396 | 0.481 |
| JAX (batched anti-diagonals) | 4.222 | — | 0.192 | — |
| Parakeet (loop, 1T) | — | 45.372 | — | 0.205 |
| Numba (parallel) | — | 3.441 | — | 0.656 |
| NumPy (anti-diagonal batched) | — | 618.156 | — | 0.597 |
| PyTorch (anti-diagonal batched) | — | 119.205 | — | 0.153 |
| JAX (vmap + lax.scan) | — | 133.052 | — | 0.331 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.830 | 4.167 | 0.449 | 0.207 |
| JAX (jit + lax.scan) | 3.145 | 27.741 | 0.199 | 0.159 |
| NumPy (batched vectorized) | — | 347.654 | — | 0.360 |
| Numba (parallel) | — | 2.668 | — | 0.948 |
| PyTorch (batched vectorized) | — | 34.764 | — | 0.043 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.354 | 13.324 | 0.451 | 2.044 |
| Parakeet (par.map) | 0.378 | — | 0.324 | — |
| Parakeet (comprehension) | 0.301 | 16.076 | 0.317 | 0.225 |
| PyTorch (torch.compile) | 0.141 | — | 4.457 | — |
| PyTorch (eager) | 0.657 | — | 0.110 | — |
| JAX (jit) | 0.305 | — | 0.195 | — |
| Parakeet (par operators) | — | 16.818 | — | 0.237 |
| Parakeet (loop, 1T) | — | 18.633 | — | 0.224 |
| NumPy (broadcast) | — | 160.620 | — | 0.176 |
| Numba (parallel) | — | 3.846 | — | 1.237 |
| Numba (1T) | — | 90.945 | — | 0.428 |
| PyTorch (CPU) | — | 43.390 | — | 0.139 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.228 | — | 0.334 | — |
| Parakeet (comprehension) | 0.241 | 4.307 | 0.353 | 0.402 |
| JAX (jit) | 4.412 | — | 0.135 | — |
| Parakeet (par operators) | — | 4.115 | — | 0.309 |
| Parakeet (loop, 1T) | — | 113.585 | — | 0.368 |
| NumPy (vectorized) | — | 1,593.678 | — | 1.565 |
| Numba (parallel) | — | 7.599 | — | 0.802 |
| Numba (1T) | — | 101.288 | — | 0.358 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.150 | — | 0.299 | — |
| Parakeet (NumPy) | 2.393 | 19.751 | 2.082 | 0.577 |
| Parakeet (comprehension) | 8.727 | 3.577 | 2.209 | 0.291 |
| PyTorch (torch.compile) | 0.409 | — | 1.423 | — |
| JAX (jit) | 0.584 | — | 2.128 | — |
| Parakeet (par operators) | — | 3.051 | — | 0.301 |
| Parakeet (loop, 1T) | — | 75.889 | — | 0.367 |
| NumPy (broadcast) | — | 1,039.852 | — | 1.319 |
| Numba (parallel) | — | 3.652 | — | 0.570 |
| PyTorch (broadcast) | — | 98.102 | — | 0.096 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.003 | 16.598 | 0.610 | 0.420 |
| Parakeet (par.parfor) | 24.352 | — | 0.390 | — |
| Parakeet (comprehension) | 0.796 | 16.269 | 0.393 | 0.345 |
| PyTorch (torch.compile) | 0.294 | — | 4.343 | — |
| JAX (jit) | 2.116 | — | 0.094 | — |
| Parakeet (par operators) | — | 8.589 | — | 0.306 |
| Parakeet (loop, 1T) | — | 58.415 | — | 0.338 |
| NumPy (slicing) | — | 37.404 | — | 0.030 |
| Numba (parallel) | — | 16.856 | — | 0.565 |
| PyTorch (conv2d) | — | 71.767 | — | 0.163 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.716 | — | 0.322 | — |
| JAX (associative_scan) | 0.861 | — | 1.823 | — |
| Parakeet (parallel scan) | — | 18.225 | — | 0.263 |
| Parakeet (SciPy lfilter) | — | 2.901 | — | 0.266 |
| Parakeet (1T) | — | 31.554 | — | 0.212 |
| SciPy (lfilter) | — | 60.309 | — | 0.061 |
| Numba (1T) | — | 19.978 | — | 0.167 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.219 | 13.101 | 0.941 | 0.512 |
| Parakeet (comprehension) | 4.097 | 13.994 | 0.771 | 0.523 |
| PyTorch (torch.compile) | 0.464 | — | 2.548 | — |
| JAX (jit) | 1.026 | — | 0.727 | — |
| Parakeet (loop, 1T) | — | 312.665 | — | 0.823 |
| NumPy (matmul + add.at) | — | 131.863 | — | 0.128 |
| Numba (parallel) | — | 15.412 | — | 3.316 |
| PyTorch (cdist + scatter) | — | 30.627 | — | 0.061 |
| scikit-learn (KMeans, 1 iter) | — | 63.692 | — | 0.109 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.7/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.284 | — | 0.530 | — |
| Parakeet (Biotite sequences to score) | 32.232 | 4.869 | 0.719 | 0.619 |
| Parakeet (score-only, multicore) | — | 1.315 | — | 0.388 |
| Parakeet (traceback, multicore) | — | 1.485 | — | 0.632 |
| Parakeet (traceback, 1T) | — | 15.057 | — | 0.586 |
| Biopython (C PairwiseAligner) | — | 16.777 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 25.433 | — | 0.027 |
| parasail (C SIMD) | — | 13.224 | — | 0.013 |
| Numba (parallel) | — | 1.463 | — | 1.401 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.821 | — | 0.710 | — |
| Parakeet (list[str] to result) | 47.043 | 2.486 | 0.672 | 0.305 |
| Parakeet (pandas Arrow strings to result) | 47.318 | 1.585 | 0.447 | 0.285 |
| Parakeet (Myers, multicore) | — | 0.867 | — | 0.659 |
| Parakeet (Myers, 1T) | — | 4.579 | — | 0.238 |
| Parakeet (naive DP, multicore) | — | 4.836 | — | 0.295 |
| edlib (C++ Myers) | — | 7.504 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.389 | — | 0.006 |
| Numba (parallel) | — | 0.820 | — | 2.669 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.790 | — | 1.728 | — |
| PyTorch (torch.compile float32) | 0.772 | — | 4.278 | — |
| Parakeet (tiled, multicore) | — | 36.889 | — | 3.735 |
| Parakeet (tiled, 1T) | — | 56.871 | — | 0.475 |
| Parakeet (naive loop, 1T) | — | 71.859 | — | 0.269 |
| RDKit (C++ BulkTanimoto) | — | 353.969 | — | 0.356 |
| Numba (parallel) | — | 3.575 | — | 0.906 |
| SciPy (cdist jaccard) | — | 7,828.259 | — | 7.845 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.889 | — | 5.317 | — |
| Parakeet (comprehension) | 2.078 | — | 5.403 | — |
| Parakeet (Biotite atoms to result) | 2.298 | — | 5.610 | — |
| PyTorch (batched SVD) | 2.087 | 7.258 | 1.269 | 0.047 |
| Parakeet (par.map, multicore) | — | 1.436 | — | 3.621 |
| Parakeet (comprehension, multicore) | — | 1.435 | — | 3.641 |
| Parakeet (naive loop, 1T) | — | 16.526 | — | 2.293 |
| NumPy (batched SVD) | — | 27.832 | — | 0.028 |
| Biotite (batched f32) | — | 26.629 | — | 0.026 |
| Parakeet (Biotite structures to result) | — | 2.582 | — | 3.211 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.471 | — | 0.357 | — |
| PyTorch (scatter_add) | 0.863 | — | 0.074 | — |
| Parakeet (scatter, multicore) | — | 18.777 | — | 0.362 |
| Parakeet (scatter, 1T) | — | 19.399 | — | 0.249 |
| Parakeet (naive loop, 1T) | — | 21.025 | — | 0.249 |
| NumPy (6× bincount) | — | 33.879 | — | 0.042 |
| Numba (1T) | — | 8.111 | — | 0.272 |
| Numba (parallel) | — | 78.583 | — | 3.449 |
| PyTorch (scatter) | — | 31.845 | — | 0.028 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.290 | 1.616 | 0.758 | 0.426 |
| Parakeet (par.parfor) | 0.286 | 1.320 | 0.461 | 0.306 |
| Parakeet (NumPy) | 0.512 | 7.304 | 2.599 | 1.920 |
| Parakeet (Biotite atoms to result) | 1.747 | — | 6.803 | — |
| PyTorch (torch.compile) | 0.091 | — | 2.112 | — |
| JAX (jit) | 0.234 | — | 0.557 | — |
| Parakeet (loop, 1T) | — | 10.614 | — | 0.317 |
| NumPy (broadcast) | — | 34.621 | — | 0.037 |
| Biotite (dihedral) | — | 44.476 | — | 0.044 |
| Numba (parallel) | — | 1.303 | — | 1.382 |
| PyTorch (vectorized) | — | 12.702 | — | 0.031 |
| Parakeet (Biotite backbone to result) | — | 7.828 | — | 5.815 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.760 | — | 0.518 | — |
| Parakeet (filter_pairs) | 2.033 | — | 0.446 | — |
| Parakeet (Biotite atoms to result) | 4.872 | 4.323 | 0.517 | 0.371 |
| PyTorch (cdist + nonzero) | 0.890 | — | 0.178 | — |
| Parakeet (cell list, multicore) | — | 1.562 | — | 0.837 |
| Parakeet (filtered comprehension) | — | 2.323 | — | 0.317 |
| Parakeet (par.filter_pairs) | — | 3.300 | — | 0.303 |
| Parakeet (loop, 1T) | — | 17.341 | — | 0.312 |
| SciPy (cKDTree.query_pairs) | — | 6.484 | — | 0.007 |
| Biotite (CellList) | — | 9.668 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 4.776 | — | 1.704 |
| SciPy (cdist full matrix) | — | 118.450 | — | 0.126 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 188.556 | 187.441 | 0.856 | 0.673 |
| Parakeet (FASTQ text pairs to result) | 261.046 | 178.724 | 0.920 | 0.599 |
| Parakeet (read comprehension) | — | 195.836 | — | 0.758 |
| Parakeet (rolling loop, 1T) | — | 599.174 | — | 1.002 |
| Numba (parallel rolling) | — | 534.295 | — | 4.261 |
| Biotite (KmerAlphabet) | — | 6,249.035 | — | 10.575 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.521 | — | 1.115 | — |
| Parakeet (list[str] to result) | 9.639 | 4.893 | 0.330 | 0.222 |
| Parakeet (packed, multicore) | — | 1.768 | — | 0.949 |
| Parakeet (packed, 1T) | — | 9.971 | — | 0.584 |
| Numba (same unitig scoring, parallel) | — | 1.701 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 10.596 | — | 1.039 | — |
| Parakeet (list[str] to abundance) | 59.088 | 66.098 | 1.097 | 0.896 |
| Parakeet (rolling EC + EM, multicore) | — | 9.193 | — | 0.800 |
| Parakeet (k-mer + EM, multicore) | — | 127.213 | — | 0.734 |
| Parakeet (rolling EC + EM, 1T) | — | 77.182 | — | 0.759 |
| salmon quant (C++ CLI, multithreaded) | — | 1,017.866 | — | 0.993 |
| Numba (parallel EC + EM) | — | 67.400 | — | 5.201 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 17.824 | 5.049 | 2.201 | 1.370 |
| Parakeet (par.parfor, 32T) | — | 3.814 | — | 1.833 |
| Parakeet (1T) | — | 25.236 | — | 0.028 |
| Numba (parallel, 32T) | — | 12.281 | — | 13.935 |
| isovar (openvax Python) | — | 15,740.524 | — | 16.096 |
| Python (pure reference) | — | 2,502.558 | — | 2.504 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic and indicator columns also have eager pandas references.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.478 | 1.870 | 0.582 | 0.627 |
| Parakeet (pandas, dense keys) | 2.135 | 4.030 | 0.515 | 1.019 |
| Parakeet (SeriesGroupBy .agg) | 2.142 | 3.901 | 0.367 | 0.714 |
| Parakeet (pandas, dynamic keys) | 11.409 | 64.325 | 0.780 | 0.929 |
| Parakeet (direct pd.DataFrame) | 15.368 | 67.487 | 0.019 | 0.075 |
| pandas (eager) | — | 25.935 | — | 0.039 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.157 | 64.270 | 0.771 | 0.853 |
| Parakeet (direct pd.DataFrame) | 41.639 | 92.301 | 0.041 | 0.112 |
| pandas (eager) | — | 15.117 | — | 0.028 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.891 | 16.409 | 0.687 | 1.206 |
| Parakeet (direct pd.DataFrame) | 13.842 | 22.346 | 0.015 | 0.032 |
| pandas (eager) | — | 10.898 | — | 0.020 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.313 | 2.765 | 0.282 | 0.410 |
| Parakeet (direct pd.DataFrame) | 4.185 | 10.218 | 0.007 | 0.009 |
| pandas (eager) | — | 5.085 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.817 | 3.660 | 0.298 | 0.730 |
| Parakeet (direct pd.Series) | 8.396 | 5.662 | 0.009 | 0.006 |
| pandas (eager) | — | 21.320 | — | 0.041 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.940 | 47.347 | 0.531 | 0.624 |
| Parakeet (direct pd.Series) | 15.278 | 12.524 | 0.014 | 0.042 |
| pandas (eager) | — | 29.366 | — | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.262 | 3.525 | 0.311 | 0.613 |
| Parakeet (direct pd.Series Arrow) | 1.448 | 3.418 | 0.004 | 0.003 |
| pandas (eager, object str) | — | 19.225 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 19.776 | — | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.996 | 12.531 | 0.398 | 0.703 |
| Parakeet (direct pd.Series Float64) | 10.124 | 13.874 | 0.012 | 0.013 |
| pandas (eager) | — | 30.259 | — | 0.034 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.851 | 4.645 | 0.278 | 0.429 |
| Parakeet (direct pd.DataFrame) | 4.542 | 8.867 | 0.005 | 0.010 |
| pandas (eager) | — | 24.543 | — | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.097 | 0.768 | 0.260 | 0.239 |
| Python class + NumPy (eager) | — | 1.548 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.657 | 3.163 | 0.172 | 0.204 |
| Parakeet (Alphabet LUT) | 1.723 | 1.310 | 0.170 | 0.215 |
| Parakeet (loop) | 1.236 | — | 0.174 | — |
| Parakeet (loop, 1T) | — | 0.716 | — | 0.343 |
| NumPy (broadcast) | — | 20.751 | — | 0.020 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.989 | 5.871 | 0.251 | 0.331 |
| pandas (eager) | — | 4.824 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.169 | 2.480 | 0.286 | 0.445 |
| pandas (eager) | — | 6.534 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.522 | 0.650 |
| Parakeet (comprehension) | 0.480 | 0.394 |
| Parakeet (par.* combinators) | 0.483 | 0.399 |
| Parakeet (par.map) | 0.474 | 0.417 |
| Parakeet (for loop) | 0.542 | 0.397 |
| Numba (parallel) | 0.368 | 1.144 |
| Faiss (IndexFlatL2) | 0.062 | 0.003 |
| SciPy (cKDTree) | 8.140 | 0.008 |
| scikit-learn (brute) | 1.160 | 0.024 |
| PyKeOps | 0.087 | 5.799 |
| PyTorch (cdist) | 0.385 | 0.020 |
| NumPy | 16.186 | 0.018 |
| JAX jit (blocked GEMM) | 0.559 | 0.213 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.230 | 0.484 |
| Parakeet (par.nn helpers) | 1.412 | 0.318 |
| Parakeet (comprehension) | 0.918 | 0.315 |
| Parakeet (par.* combinators) | 1.227 | 0.321 |
| Parakeet (for loop) | 3.297 | 0.316 |
| Numba (parallel) | 0.704 | 1.891 |
| PyKeOps | 0.231 | 5.032 |
| SciPy (cdist) | 1.791 | 0.008 |
| PyTorch (cdist) | 0.798 | 0.004 |
| NumPy | 22.307 | 0.023 |
| JAX jit (blocked GEMM) | 2.407 | 0.144 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.824 | 0.002 |
| Parakeet (comprehension) | 1.910 | 0.002 |
| Parakeet (par.* combinators) | 1.772 | 0.002 |
| Parakeet (par.map) | 1.873 | 0.002 |
| Parakeet (for loop) | 1.747 | 0.002 |
| Numba (parallel) | 5.259 | 0.004 |
| Faiss (IndexFlatL2) | 1.006 | 0.004 |
| SciPy (cKDTree) | 14.994 | 0.022 |
| scikit-learn (brute) | 21.084 | 0.023 |
| PyKeOps | 2.368 | 0.005 |
| PyTorch (cdist) | 1.730 | 0.019 |
| NumPy | 339.973 | 0.375 |
| JAX jit (blocked GEMM) | 6.126 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.603 | 0.005 |
| Parakeet (par.nn helpers) | 4.424 | 0.005 |
| Parakeet (comprehension) | 3.666 | 0.004 |
| Parakeet (par.* combinators) | 4.416 | 0.005 |
| Parakeet (for loop) | 27.633 | 0.019 |
| Numba (parallel) | 6.067 | 0.005 |
| PyKeOps | 4.431 | 0.008 |
| SciPy (cdist) | 88.791 | 0.085 |
| PyTorch (cdist) | 30.927 | 0.086 |
| NumPy | 432.179 | 0.376 |
| JAX jit (blocked GEMM) | 13.208 | 0.125 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.227 | 0.317 |
| Parakeet (par.nn helpers) | 2.442 | 0.316 |
| Parakeet (par.* combinators) | 12.622 | 1.043 |
| PyTorch SDPA | 0.446 | 0.008 |
| NumPy | 6.162 | 0.017 |
| JAX jit (causal SDPA) | 4.203 | 0.111 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.456 | 0.344 |
| Parakeet (par.nn helpers) | 2.519 | 0.338 |
| Parakeet (par.* combinators) | 24.220 | 0.314 |
| PyTorch (cross_entropy) | 0.503 | 0.005 |
| NumPy | 3.598 | 0.013 |
| JAX jit (blocked logsumexp) | 4.853 | 0.173 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.799 | 0.335 |
| Parakeet (comprehension) | 0.788 | 0.327 |
| Parakeet (NumPy broadcast) | 0.719 | 0.336 |
| Parakeet (for loop) | 0.697 | 0.294 |
| Numba (parallel) | 0.787 | 2.802 |
| Numba (serial) | 0.269 | 0.437 |
| PyTorch (scatter_add) | 0.470 | 0.001 |
| NumPy | 0.714 | 0.001 |
| JAX jit (segment sum) | 0.905 | 0.084 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.29.7 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`e1f9a1e0a055`](https://github.com/iskandr/parakeet/commit/e1f9a1e0a055ea9f522cddf45733060abca3d776).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-3iAyV5cQFxPMcl9ymEpByl) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-239NR9LwmeXpyy7NDeyIvg) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-Kn4ITJR8FrQrco0j7HfSO6) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-pgqoYv0V1gzg7jJeQuPTPd) · [local_containers](https://modal.com/apps/iskandr/main/ap-2TViu68Fac3fwoXetUkjeQ) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-cI6QHXyfhAlqCc5nVMP2PN) · [index_networks](https://modal.com/apps/iskandr/main/ap-3E3tHASig1LIzPuu2Uy3wj) · [isovar](https://modal.com/apps/iskandr/main/ap-csgDBEUumCbWhc4hFSdSjH) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-O2Vdrr8dUeKA3MdlpAIiUW) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-zenfjPyyvCiPw9AE51qmg2) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-R2AC8Yb5aUGvjaqyuRHu8E) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-8VyGcCXAt1TzT4OZr8atQJ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-RifKLfwpF4Y8cJWUSuF3Eu) · [pandas](https://modal.com/apps/iskandr/main/ap-9JaNlWaHKA1CmGQBjLSAe2) · [torch_interop](https://modal.com/apps/iskandr/main/ap-zswJdBnUQieDapW3M4V9mV) · [nanogpt](https://modal.com/apps/iskandr/main/ap-x0FtTkFDFQjbeJqSelm7OY) · [trees](https://modal.com/apps/iskandr/main/ap-NlEH3RgDImCp8WUa9GkttQ) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-5KFQH8MN4IkOHaDkEwjSNQ)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-KOQqyUyP8rnBYWNjAM2VWM) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-hCBr9f8U5ZUpKQZplrbmzo) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-DYUJaBZIyQXcHBqwQ3GRrP) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-Olnn5WeCmQZUU0vt1M7YMs) · [local_containers](https://modal.com/apps/iskandr/main/ap-KPgv9o8O3hkegZaEVXYDKU) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-Mh6mzBzJO7ZZHuyDXGe4fW) · [index_networks](https://modal.com/apps/iskandr/main/ap-uPTdYX6NP4pehFi6aQDUAl) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-AehikQ8N4f6kkvH3Lrf1RS) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-Io60J69jTU9G5NwOlEZZYS) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-CPWZNA69meapfbXO8jmsFJ) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-uUGKeLuTdtd2J17Zb4jZX1) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-chCoUTgUcaErr2UoedXCRu) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-fT1ESJsLJQtkB7QuRWLmMP) · [torch_interop](https://modal.com/apps/iskandr/main/ap-asg6GluEMBnOTcF7186wDQ) · [nanogpt](https://modal.com/apps/iskandr/main/ap-Tcdnwf1PAqnVQycZmGaFGD) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-VZP6p6QPMcu3JkJq7swBaE)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.7/benchmarks)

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

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 1,024)

![Four matrix factors and one vector (width 1,024)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.194 | 0.517 | 0.669 | 0.381 |
| Parakeet (source order) | 213.657 | 5.928 | 1.042 | 0.144 |
| JAX jit (factored) | 0.196 | 0.844 | 0.180 | 0.108 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.183 | 0.461 | 0.460 | 0.139 |
| Parakeet (source order) | 0.715 | 0.254 | 0.361 | 0.128 |
| JAX jit (factored) | 0.198 | 0.210 | 0.152 | 0.034 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.140 | 0.344 | 0.453 | 0.151 |
| Parakeet (source order) | 0.980 | 1.125 | 0.416 | 0.144 |
| JAX jit (factored) | 0.203 | 0.430 | 0.096 | 0.046 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.305 | 0.465 | 0.585 | 0.130 |
| Parakeet (separate projections) | 0.340 | 0.464 | 0.562 | 0.004 |
| JAX jit (factored) | 0.337 | 2.105 | 2.944 | 0.041 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.384 | 5.606 | 0.685 | 0.744 |
| JAX jit (sorted segment reductions) | 0.469 | 5.125 | 0.397 | 0.454 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.924 | 2.464 | 0.373 | 0.224 |
| JAX jit (rolling hyperplane JVP) | 3.292 | 8.229 | 0.140 | 0.303 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.731 | 1.675 | 0.504 | 0.651 |
| JAX jit (rolling hyperplanes) | 3.258 | 4.177 | 0.231 | 0.520 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.932 | 1.490 | 0.327 | 0.521 |
| Parakeet (Arrow input) | 4.868 | 4.701 | 0.227 | 0.225 |
| pandas Categorical | — | 0.054 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.179 | 0.847 | 0.188 | 0.170 |
| JAX jit (static dictionary) | 0.192 | 0.309 | 0.078 | 0.091 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.408 | 1.007 | 0.439 | 0.521 |
| JAX jit (packed gather) | 0.336 | 0.666 | 0.164 | 0.147 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.607 | 11.840 | 0.004 | 0.470 |
| PyTorch eager | 0.473 | 2.642 | 0.002 | 0.004 |
| torch.compile | 0.426 | 0.331 | 1.958 | 2.107 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 12.779 | 197.276 | 21.614 | 17.382 |
| PyTorch eager | 5.420 | 27.603 | 0.011 | 0.034 |
| torch.compile | 2.165 | 12.441 | 10.552 | 5.385 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.806 | 1.274 | 2.134 | 0.458 |
| PyTorch eager | 0.068 | 0.366 | 0.147 | 0.028 |
| torch.compile | 0.129 | 0.205 | 5.441 | 21.864 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.456 | 1.555 | 1.812 | 0.747 |
| xarray with CuPy | 0.411 | — | 0.285 | — |
| xarray with NumPy | — | 3.914 | — | 0.008 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.889 | 2.599 | 0.547 | 0.801 |
| xarray with CuPy | 0.658 | — | 0.107 | — |
| xarray with NumPy | — | 6.183 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.376 | 2.616 | 0.461 | 0.295 |
| CuPy sparse | 0.561 | — | 8.997 | — |
| SciPy sparse | — | 6.277 | — | 0.010 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.562 | 2.551 | 0.480 | 0.342 |
| CuPy | 1.725 | — | 5.878 | — |
| Parakeet (Arrow batch to result) | 1.975 | 3.202 | 0.003 | 0.006 |
| NumPy | — | 0.517 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 4.633 | 20.738 | 2.130 | 1.223 |
| CuPy | 0.821 | — | 5.404 | — |
| NumPy | — | 4.653 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.984 | 1.122 | 1.766 | 1.014 |
| CuPy | 0.849 | — | 6.796 | — |
| NumPy | — | 5.655 | — | 0.007 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.452 | 1.418 | 0.999 | 0.660 |
| CuPy | 0.491 | — | 1.296 | — |
| NumPy | — | 0.768 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.303 | 1.282 | 1.792 | 0.479 |
| CuPy | 0.311 | — | 0.325 | — |
| NumPy | — | 0.503 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.474 | 1.952 | 0.957 | 0.795 |
| CuPy | 0.893 | — | 0.099 | — |
| NumPy | — | 1.353 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.291 | 0.913 | 0.387 | 0.281 |
| CuPy | 0.126 | — | 0.517 | — |
| NumPy | — | 0.395 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.305 | 0.192 | 0.248 | 0.216 |
| RDKit bulk (CPU) | 0.025 | 0.035 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.031 | 9.739 | 0.010 | 0.011 |
| RDKit parse and bulk (CPU) | 5.337 | 5.848 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.7/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.225 | 0.829 | 0.300 | 0.568 |
| CuPy | 0.326 | — | 4.761 | — |
| NumPy | — | 9.425 | — | 0.015 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.224 | 0.718 | 0.206 | 0.218 |
| CuPy | 0.202 | — | 0.163 | — |
| NumPy | — | 0.995 | — | 0.001 |

<!-- end measurements -->
