# Release benchmarks

<a id="overview"></a>

Parakeet v1.30.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.30.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.606 | 598.071 | 0.663 | 1.587 |
| Parakeet (comprehension) | 29.611 | 586.311 | 0.567 | 1.060 |
| Parakeet (par.* combinators) | 31.557 | 533.472 | 0.561 | 1.046 |
| Parakeet (par.map) | 29.589 | 569.054 | 0.241 | 0.962 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.482 | — | 0.255 | — |
| torch.compile | 17.857 | — | 5.407 | — |
| torch.compile (broadcast) | 73.776 | — | 6.739 | — |
| JAX jit | 130.380 | — | 0.349 | — |
| JAX jit (blocked GEMM) | 24.805 | 1,044.959 | 1.837 | 1.062 |
| Faiss (IndexFlatL2) | 18.381 | 2,061.848 | 0.100 | 5.951 |
| PyKeOps | 42.673 | 1,310.881 | 0.164 | 6.761 |
| Numba (parallel) | — | 1,963.713 | — | 3.546 |
| SciPy (cKDTree) | — | 2,882.203 | — | 3.026 |
| scikit-learn (brute) | — | 10,261.006 | — | 10.299 |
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
| Parakeet (NumPy style) · untiled | 7.925 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.139 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.939 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.153 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.159 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.196 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.176 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.205 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.262 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.428 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.303 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.434 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.196 | 1,963.862 | 1.873 | 2.515 |
| Parakeet (par.nn helpers) | 68.186 | 2,079.764 | 0.324 | 2.284 |
| Parakeet (comprehension) | 68.204 | 1,509.012 | 0.980 | 1.886 |
| Parakeet (par.* combinators) | 68.165 | 1,909.589 | 0.323 | 2.215 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.732 | — | 0.090 | — |
| torch.compile | 34.376 | — | 3.540 | — |
| torch.compile (broadcast) | 91.075 | — | 2.887 | — |
| JAX jit | 148.521 | — | 8.128 | — |
| JAX jit (blocked GEMM) | 49.142 | 4,509.098 | 1.434 | 4.969 |
| PyKeOps | 46.505 | 2,386.702 | 0.140 | 7.668 |
| Numba (parallel) | — | 2,462.867 | — | 4.341 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.588 | 2,943.278 | 2.272 | 3.419 |
| Parakeet (par.nn helpers) | 27.600 | 3,045.732 | 0.333 | 3.518 |
| Parakeet (par.* combinators) | 46.747 | 5,826.807 | 3.006 | 7.195 |
| CuPy | 122.887 | — | 4.335 | — |
| PyTorch SDPA | 12.480 | 224.383 | 0.075 | 0.231 |
| torch.compile | 12.551 | — | 0.101 | — |
| JAX jit | 22.534 | — | 3.808 | — |
| JAX jit (causal SDPA) | 22.542 | 2,208.682 | 0.545 | 2.212 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.731 | 19.878 | 0.415 | 0.409 |
| Parakeet (comprehension) | 13.430 | 23.337 | 0.367 | 0.403 |
| Parakeet (NumPy broadcast) | 13.427 | 25.042 | 0.269 | 0.367 |
| Parakeet (for loop) | 13.439 | 24.883 | 0.324 | 0.374 |
| CuPy | 26.336 | — | 0.870 | — |
| PyTorch (scatter_add) | 26.332 | 90.670 | 0.065 | 0.093 |
| torch.compile | 13.200 | — | 0.830 | — |
| JAX jit | 16.501 | — | 0.169 | — |
| JAX jit (segment sum) | 25.549 | 79.212 | 0.148 | 0.213 |
| Numba (parallel) | — | 31.301 | — | 3.329 |
| Numba (serial) | — | 52.807 | — | 0.876 |
| NumPy | — | 159.267 | — | 0.154 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 95.318 | — | 1.772 | — |
| Parakeet (BFS->DFS, CUDA) | 95.961 | — | 1.570 | — |
| XGBoost (CUDA hist, 1 tree) | 5.312 | — | 0.084 | — |
| Parakeet (pure BFS, 1T) | — | 24.667 | — | 0.905 |
| Parakeet (pure BFS, multicore) | — | 12.419 | — | 0.910 |
| Parakeet (BFS->DFS, 1T) | — | 27.109 | — | 1.056 |
| Parakeet (BFS->DFS, multicore) | — | 13.238 | — | 1.150 |
| scikit-learn (HistGB) | — | 69.165 | — | 0.116 |
| LightGBM (1 tree) | — | 4.593 | — | 0.037 |
| XGBoost (hist, 1 tree) | — | 4.047 | — | 0.017 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 53.725 | — | 0.053 | — |
| Parakeet (BFS->DFS, CUDA) | 55.249 | — | 0.056 | — |
| XGBoost (CUDA hist, 1 tree) | 5.651 | — | 0.012 | — |
| Parakeet (pure BFS, 1T) | — | 10.229 | — | 0.011 |
| Parakeet (pure BFS, multicore) | — | 6.646 | — | 0.007 |
| Parakeet (BFS->DFS, 1T) | — | 10.438 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | — | 6.005 | — | 0.009 |
| scikit-learn (HistGB) | — | 57.360 | — | 0.076 |
| LightGBM (1 tree) | — | 6.888 | — | 0.029 |
| XGBoost (hist, 1 tree) | — | 2.942 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.567 | 12,450.642 | 1.487 | 10.868 |
| Parakeet (par.nn helpers) | 37.582 | 12,580.663 | 0.243 | 12.780 |
| Parakeet (par.* combinators) | 86.610 | 161,212.800 | 1.383 | 152.229 |
| CuPy | 74.882 | — | 0.602 | — |
| PyTorch (cross_entropy) | 19.382 | 996.609 | 0.022 | 0.968 |
| torch.compile | 11.684 | — | 1.570 | — |
| JAX jit | 15.808 | — | 5.050 | — |
| JAX jit (blocked logsumexp) | 21.634 | 2,537.594 | 1.219 | 2.425 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 0.989 | 1.777 | 0.006 / 0.162 | 96 → 87 | 6.69e-05 |
| Medium | 4.280 | 5.394 | 0.077 / 0.330 | 178 → 149 | 6.7e-05 |
| Large | 16.515 | 16.803 | 2.669 / 1.232 | 307 → 193 | 5.59e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.587 | 30.318 | 0.497 | 0.137 | 0 | 0 | — |
| Parakeet functional FP32 | 4.758 | 34.361 | 10.678 | 9.763 | 9.2e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.051 | — | 15.571 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 8.325 | — | 5.881 | — | 7.2e-05 | — | 124 |
| Parakeet resident TF32 | 1.077 | — | 9.623 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 0.989 | — | 6.783 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.039 | — | 14.462 | — | 7.7e-05 | — | 106 |
| torch.compile FP32 | 2.520 | 23.748 | 11.034 | 24.420 | 3.3e-08 | 1e-07 | — |
| torch.compile TF32 | 2.506 | — | 3.971 | — | 7.4e-05 | — | — |
| torch.compile SDPA TF32 | 2.637 | — | 7.297 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.743 | 32.601 | 31.624 | 1.562 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.043 | — | 11.270 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.315 | 29.377 | 8.140 | 0.853 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.777 | — | 4.596 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 40.488 | — | 10.281 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.141 | 206.399 | 0.026 | 0.544 | 0 | 0 | — |
| Parakeet functional FP32 | 23.388 | 336.209 | 17.746 | 29.332 | 2.4e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.444 | — | 14.902 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 47.838 | — | 9.828 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.721 | — | 25.248 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.280 | — | 16.720 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.284 | — | 20.561 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 8.346 | 140.566 | 8.510 | 14.793 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.982 | — | 6.477 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.114 | — | 7.479 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.030 | 264.382 | 42.070 | 1.323 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.473 | — | 14.951 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.990 | 268.084 | 12.756 | 1.177 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.394 | — | 5.989 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 425.012 | — | 30.650 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.736 | 1,045.546 | 0.065 | 1.858 | 0 | 0 | — |
| Parakeet functional FP32 | 103.417 | 2,048.446 | 35.634 | 55.350 | 2.4e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 23.370 | — | 31.263 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 149.767 | — | 17.475 | — | 8.1e-05 (4 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.591 | — | 49.019 | — | 7.7e-05 (4 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 16.515 | — | 32.503 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 28.969 | — | 41.324 | — | 8.1e-05 (5 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.162 | 882.172 | 12.871 | 19.131 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.207 | — | 9.004 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.814 | — | 8.020 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.009 | 1,442.554 | 42.224 | 2.817 | 2e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.504 | — | 16.055 | — | 8.2e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.221 | 1,347.646 | 14.465 | 2.627 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.803 | — | 7.345 | — | 8.2e-05 (5 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,809.297 | — | 56.296 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.30.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.098 | 0.508 |
| Parakeet TF32 PTX | 8.285 | 26.359 |
| Parakeet TF32 NVRTC | 7.372 | 24.240 |
| Parakeet TF32 nvcc | 7.476 | 24.615 |
| torch.compile FP32 | 8.775 | 10.910 |
| torch.compile TF32 | 3.969 | 6.378 |
| torch.compile SDPA TF32 | 4.044 | 6.654 |
| JAX jit FP32 | 10.890 | 42.334 |
| JAX jit TF32 | 6.155 | 15.324 |
| JAX tuned (QKV + SDPA) FP32 | 10.106 | 13.057 |
| JAX tuned (QKV + SDPA) TF32 | 5.341 | 5.995 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.722 | 1,308.299 | 0.685 | 3.173 |
| Parakeet (2D comprehension) | 26.064 | 1,028.230 | 0.495 | 1.268 |
| PyTorch (CUDA eager) | 302.194 | — | 0.480 | — |
| PyTorch (CUDA torch.compile) | 16.586 | — | 164.787 | — |
| JAX (CUDA jit) | 26.086 | — | 7.844 | — |
| Numba (parallel) | — | 1,021.963 | — | 1.874 |
| PyTorch (shifted stencil) | — | 17,057.849 | — | 16.557 |
| JAX (jit shifted stencil) | — | 2,166.380 | — | 3.402 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 66.993 | 756.933 | 3.397 | 1.244 |
| Parakeet (online parfor, O(N) mem) | 1,174.463 | 1,161.509 | 1.624 | 1.418 |
| PyTorch (CUDA eager) | 46.937 | — | 0.622 | — |
| PyTorch (CUDA torch.compile) | 16.967 | — | 39.751 | — |
| JAX (CUDA jit) | 12.860 | — | 6.388 | — |
| SciPy (cdist + logsumexp) | — | 21,009.980 | — | 21.820 |
| Numba (parallel online) | — | 1,212.614 | — | 2.956 |
| PyTorch (cdist + logsumexp) | — | 2,602.869 | — | 2.641 |
| JAX (jit + logsumexp) | — | 1,140.670 | — | 1.301 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.279 | 623.770 | 0.428 | 0.829 |
| Parakeet (NumPy vectorized) | 12.152 | 626.706 | 0.701 | 1.033 |
| PyTorch (CUDA eager) | 870.936 | — | 0.872 | — |
| JAX (CUDA jit) | 35.030 | — | 0.257 | — |
| NumPy (vectorized RK4) | — | 27,282.104 | — | 27.450 |
| Numba (parallel) | — | 608.032 | — | 1.109 |
| PyTorch (vectorized RK4) | — | 9,761.167 | — | 10.594 |
| JAX (jit + fori_loop) | — | 4,064.659 | — | 4.702 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,350.620 | 918.681 | 1.906 | 1.214 |
| Parakeet (par.value_and_grad) | 77.362 | 2,964.208 | 1.144 | 3.679 |
| Parakeet (closed-form grad) | 76.130 | 3,032.195 | 1.072 | 3.402 |
| PyTorch (CUDA autograd) | 41.389 | — | 0.198 | — |
| JAX (CUDA jit + value_and_grad) | 31.725 | — | 0.610 | — |
| NumPy (vectorized GD) | — | 2,628.383 | — | 2.653 |
| Numba (parallel) | — | 1,130.337 | — | 2.421 |
| PyTorch (autograd GD) | — | 6,310.328 | — | 7.517 |
| JAX (jit + value_and_grad) | — | 5,033.916 | — | 4.846 |
| scikit-learn (L-BFGS solver) | — | 616.053 | — | 0.655 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.604 | 21.631 | 0.468 | 0.694 |
| JAX (sorted segment sum) | 6.892 | — | 0.236 | — |
| Parakeet (comprehension) | — | 19.236 | — | 0.332 |
| Parakeet (loop, 1T) | — | 23.581 | — | 0.344 |
| SciPy (scipy.sparse CSR) | — | 56.773 | — | 0.062 |
| Numba (parallel) | — | 35.206 | — | 1.129 |
| PyTorch (sparse CSR mm) | — | 26.009 | — | 0.064 |
| JAX (jit segment_sum) | — | 153.128 | — | 0.385 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.093 | 1.760 | 0.481 | 0.398 |
| JAX (batched anti-diagonals) | 4.827 | — | 0.196 | — |
| Parakeet (loop, 1T) | — | 28.180 | — | 0.241 |
| Numba (parallel) | — | 2.321 | — | 0.939 |
| NumPy (anti-diagonal batched) | — | 930.840 | — | 0.917 |
| PyTorch (anti-diagonal batched) | — | 169.666 | — | 0.161 |
| JAX (vmap + lax.scan) | — | 52.239 | — | 0.386 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.809 | 2.842 | 0.540 | 0.270 |
| JAX (jit + lax.scan) | 3.804 | 35.259 | 0.199 | 0.238 |
| NumPy (batched vectorized) | — | 342.118 | — | 0.369 |
| Numba (parallel) | — | 4.289 | — | 1.465 |
| PyTorch (batched vectorized) | — | 79.762 | — | 0.076 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.998 | 17.902 | 0.530 | 1.980 |
| Parakeet (par.map) | 1.072 | — | 0.404 | — |
| Parakeet (comprehension) | 0.929 | 16.355 | 0.376 | 0.229 |
| PyTorch (torch.compile) | 0.154 | — | 6.223 | — |
| PyTorch (eager) | 0.672 | — | 0.086 | — |
| JAX (jit) | 0.377 | — | 0.243 | — |
| Parakeet (par operators) | — | 16.744 | — | 0.252 |
| Parakeet (loop, 1T) | — | 14.415 | — | 0.223 |
| NumPy (broadcast) | — | 165.387 | — | 0.190 |
| Numba (parallel) | — | 3.881 | — | 1.098 |
| Numba (1T) | — | 103.147 | — | 0.448 |
| PyTorch (CPU) | — | 33.220 | — | 0.102 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.281 | — | 0.364 | — |
| Parakeet (comprehension) | 0.308 | 3.816 | 0.393 | 0.217 |
| JAX (jit) | 4.763 | — | 0.162 | — |
| Parakeet (par operators) | — | 3.905 | — | 0.238 |
| Parakeet (loop, 1T) | — | 90.988 | — | 0.289 |
| NumPy (vectorized) | — | 623.617 | — | 0.645 |
| Numba (parallel) | — | 6.905 | — | 0.631 |
| Numba (1T) | — | 85.171 | — | 0.289 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.281 | — | 0.351 | — |
| Parakeet (NumPy) | 2.482 | 9.131 | 2.606 | 0.571 |
| Parakeet (comprehension) | 9.768 | 3.764 | 2.654 | 0.261 |
| PyTorch (torch.compile) | 0.467 | — | 1.765 | — |
| JAX (jit) | 0.621 | — | 2.700 | — |
| Parakeet (par operators) | — | 2.795 | — | 0.215 |
| Parakeet (loop, 1T) | — | 61.523 | — | 0.310 |
| NumPy (broadcast) | — | 1,022.533 | — | 1.056 |
| Numba (parallel) | — | 3.777 | — | 0.548 |
| PyTorch (broadcast) | — | 105.967 | — | 0.093 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.074 | 20.858 | 0.772 | 0.418 |
| Parakeet (par.parfor) | 24.869 | — | 0.448 | — |
| Parakeet (comprehension) | 1.015 | 18.617 | 0.513 | 0.361 |
| PyTorch (torch.compile) | 0.313 | — | 6.753 | — |
| JAX (jit) | 2.255 | — | 0.099 | — |
| Parakeet (par operators) | — | 13.469 | — | 0.329 |
| Parakeet (loop, 1T) | — | 62.015 | — | 0.359 |
| NumPy (slicing) | — | 25.800 | — | 0.042 |
| Numba (parallel) | — | 9.846 | — | 0.536 |
| PyTorch (conv2d) | — | 50.211 | — | 0.072 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.053 | — | 0.376 | — |
| JAX (associative_scan) | 0.899 | — | 2.439 | — |
| Parakeet (parallel scan) | — | 16.523 | — | 0.228 |
| Parakeet (SciPy lfilter) | — | 20.712 | — | 0.253 |
| Parakeet (1T) | — | 33.736 | — | 0.219 |
| SciPy (lfilter) | — | 67.531 | — | 0.066 |
| Numba (1T) | — | 27.282 | — | 0.162 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.382 | 13.310 | 1.114 | 0.533 |
| Parakeet (comprehension) | 4.462 | 16.255 | 0.951 | 0.530 |
| PyTorch (torch.compile) | 0.606 | — | 2.903 | — |
| JAX (jit) | 1.032 | — | 0.695 | — |
| Parakeet (loop, 1T) | — | 312.976 | — | 0.723 |
| NumPy (matmul + add.at) | — | 142.143 | — | 0.138 |
| Numba (parallel) | — | 13.115 | — | 3.219 |
| PyTorch (cdist + scatter) | — | 14.079 | — | 0.042 |
| scikit-learn (KMeans, 1 iter) | — | 56.474 | — | 0.109 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.30.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.674 | — | 0.654 | — |
| Parakeet (Biotite sequences to score) | 29.513 | 2.954 | 0.933 | 0.407 |
| Parakeet (score-only, multicore) | — | 1.017 | — | 0.279 |
| Parakeet (traceback, multicore) | — | 1.111 | — | 0.411 |
| Parakeet (traceback, 1T) | — | 10.677 | — | 0.381 |
| Biopython (C PairwiseAligner) | — | 13.403 | — | 0.015 |
| Biotite (Cython align_optimal) | — | 18.208 | — | 0.019 |
| parasail (C SIMD) | — | 8.963 | — | 0.009 |
| Numba (parallel) | — | 1.190 | — | 1.053 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.904 | — | 0.843 | — |
| Parakeet (list[str] to result) | 51.060 | 1.486 | 0.869 | 0.212 |
| Parakeet (pandas Arrow strings to result) | 49.742 | 1.369 | 0.574 | 0.202 |
| Parakeet (Myers, multicore) | — | 0.827 | — | 0.461 |
| Parakeet (Myers, 1T) | — | 3.844 | — | 0.166 |
| Parakeet (naive DP, multicore) | — | 3.264 | — | 0.200 |
| edlib (C++ Myers) | — | 5.354 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 4.018 | — | 0.004 |
| Numba (parallel) | — | 0.760 | — | 1.912 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 5.033 | — | 2.167 | — |
| PyTorch (torch.compile float32) | 0.819 | — | 5.185 | — |
| Parakeet (tiled, multicore) | — | 19.677 | — | 2.481 |
| Parakeet (tiled, 1T) | — | 20.880 | — | 0.429 |
| Parakeet (naive loop, 1T) | — | 54.776 | — | 0.197 |
| RDKit (C++ BulkTanimoto) | — | 237.085 | — | 0.256 |
| Numba (parallel) | — | 1.826 | — | 0.636 |
| SciPy (cdist jaccard) | — | 6,583.412 | — | 6.591 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.278 | — | 6.541 | — |
| Parakeet (comprehension) | 1.341 | — | 6.728 | — |
| Parakeet (Biotite atoms to result) | 3.378 | — | 7.139 | — |
| PyTorch (batched SVD) | 2.456 | 6.183 | 1.442 | 0.050 |
| Parakeet (par.map, multicore) | — | 1.182 | — | 2.842 |
| Parakeet (comprehension, multicore) | — | 1.276 | — | 2.837 |
| Parakeet (naive loop, 1T) | — | 13.121 | — | 1.967 |
| NumPy (batched SVD) | — | 26.349 | — | 0.027 |
| Biotite (batched f32) | — | 23.746 | — | 0.025 |
| Parakeet (Biotite structures to result) | — | 2.619 | — | 3.200 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.594 | — | 0.430 | — |
| PyTorch (scatter_add) | 0.983 | — | 0.078 | — |
| Parakeet (scatter, multicore) | — | 25.863 | — | 0.324 |
| Parakeet (scatter, 1T) | — | 16.933 | — | 0.239 |
| Parakeet (naive loop, 1T) | — | 21.916 | — | 0.248 |
| NumPy (6× bincount) | — | 29.321 | — | 0.030 |
| Numba (1T) | — | 7.307 | — | 0.286 |
| Numba (parallel) | — | 54.653 | — | 2.281 |
| PyTorch (scatter) | — | 16.728 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.431 | 1.434 | 0.915 | 0.384 |
| Parakeet (par.parfor) | 0.426 | 1.466 | 0.561 | 0.302 |
| Parakeet (NumPy) | 0.593 | 6.225 | 3.235 | 1.939 |
| Parakeet (Biotite atoms to result) | 3.662 | — | 9.518 | — |
| PyTorch (torch.compile) | 0.123 | — | 2.642 | — |
| JAX (jit) | 0.384 | — | 0.656 | — |
| Parakeet (loop, 1T) | — | 11.873 | — | 0.311 |
| NumPy (broadcast) | — | 30.384 | — | 0.032 |
| Biotite (dihedral) | — | 37.608 | — | 0.038 |
| Numba (parallel) | — | 1.327 | — | 1.244 |
| PyTorch (vectorized) | — | 14.135 | — | 0.022 |
| Parakeet (Biotite backbone to result) | — | 7.396 | — | 5.980 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.917 | — | 0.649 | — |
| Parakeet (filter_pairs) | 2.215 | — | 0.522 | — |
| Parakeet (Biotite atoms to result) | 5.429 | 3.655 | 0.643 | 0.359 |
| PyTorch (cdist + nonzero) | 0.988 | — | 0.083 | — |
| Parakeet (cell list, multicore) | — | 1.856 | — | 0.807 |
| Parakeet (filtered comprehension) | — | 2.169 | — | 0.296 |
| Parakeet (par.filter_pairs) | — | 2.691 | — | 0.293 |
| Parakeet (loop, 1T) | — | 15.153 | — | 0.273 |
| SciPy (cKDTree.query_pairs) | — | 6.194 | — | 0.006 |
| Biotite (CellList) | — | 7.385 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.447 | — | 1.592 |
| SciPy (cdist full matrix) | — | 113.744 | — | 0.106 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 199.267 | 140.304 | 1.090 | 0.586 |
| Parakeet (FASTQ text pairs to result) | 340.522 | 133.201 | 1.232 | 0.581 |
| Parakeet (read comprehension) | — | 138.605 | — | 0.682 |
| Parakeet (rolling loop, 1T) | — | 417.298 | — | 0.771 |
| Numba (parallel rolling) | — | 530.324 | — | 3.034 |
| Biotite (KmerAlphabet) | — | 6,517.629 | — | 11.967 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 7.348 | — | 1.323 | — |
| Parakeet (list[str] to result) | 11.309 | 5.342 | 0.401 | 0.227 |
| Parakeet (packed, multicore) | — | 1.667 | — | 0.958 |
| Parakeet (packed, 1T) | — | 12.800 | — | 0.456 |
| Numba (same unitig scoring, parallel) | — | 1.879 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 13.862 | — | 1.289 | — |
| Parakeet (list[str] to abundance) | 83.716 | 47.042 | 1.352 | 0.852 |
| Parakeet (rolling EC + EM, multicore) | — | 11.324 | — | 0.748 |
| Parakeet (k-mer + EM, multicore) | — | 154.289 | — | 0.715 |
| Parakeet (rolling EC + EM, 1T) | — | 92.801 | — | 0.698 |
| salmon quant (C++ CLI, multithreaded) | — | 784.311 | — | 0.799 |
| Numba (parallel EC + EM) | — | 83.094 | — | 5.099 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 20.081 | 4.239 | 2.483 | 0.913 |
| Parakeet (par.parfor, 32T) | — | 4.194 | — | 1.339 |
| Parakeet (1T) | — | 29.980 | — | 0.034 |
| Numba (parallel, 32T) | — | 11.032 | — | 13.675 |
| isovar (openvax Python) | — | 10,609.038 | — | 11.061 |
| Python (pure reference) | — | 1,713.210 | — | 1.809 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic and indicator columns also have eager pandas references.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.320 | 1.871 | 0.712 | 0.605 |
| Parakeet (pandas, dense keys) | 3.187 | 4.195 | 0.629 | 1.025 |
| Parakeet (SeriesGroupBy .agg) | 3.073 | 3.818 | 0.504 | 0.735 |
| Parakeet (pandas, dynamic keys) | 22.530 | 60.659 | 0.993 | 0.953 |
| Parakeet (direct pd.DataFrame) | 22.221 | 63.113 | 0.040 | 0.056 |
| pandas (eager) | — | 21.898 | — | 0.029 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 48.632 | 65.583 | 1.002 | 0.805 |
| Parakeet (direct pd.DataFrame) | 56.950 | 64.228 | 0.074 | 0.074 |
| pandas (eager) | — | 18.517 | — | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.370 | 14.510 | 0.716 | 1.077 |
| Parakeet (direct pd.DataFrame) | 11.423 | 18.759 | 0.012 | 0.023 |
| pandas (eager) | — | 8.186 | — | 0.014 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.181 | 2.479 | 0.295 | 0.365 |
| Parakeet (direct pd.DataFrame) | 4.111 | 6.995 | 0.007 | 0.008 |
| pandas (eager) | — | 4.872 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.766 | 11.443 | 0.312 | 0.567 |
| Parakeet (direct pd.Series) | 8.281 | 12.694 | 0.010 | 0.012 |
| pandas (eager) | — | 29.609 | — | 0.039 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.069 | 27.117 | 0.574 | 0.546 |
| Parakeet (direct pd.Series) | 14.492 | 20.779 | 0.013 | 0.023 |
| pandas (eager) | — | 34.435 | — | 0.030 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.099 | 1.764 | 0.320 | 0.534 |
| Parakeet (direct pd.Series Arrow) | 1.290 | 2.058 | 0.004 | 0.002 |
| pandas (eager, object str) | — | 17.906 | — | 0.026 |
| pandas (eager, pyarrow str) | — | 18.235 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.336 | 11.872 | 0.410 | 0.604 |
| Parakeet (direct pd.Series Float64) | 7.980 | 12.769 | 0.010 | 0.015 |
| pandas (eager) | — | 26.910 | — | 0.037 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.599 | 4.419 | 0.288 | 0.388 |
| Parakeet (direct pd.DataFrame) | 3.911 | 8.366 | 0.005 | 0.009 |
| pandas (eager) | — | 24.223 | — | 0.031 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.983 | 0.563 | 0.271 | 0.221 |
| Python class + NumPy (eager) | — | 1.428 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.364 | 2.287 | 0.180 | 0.177 |
| Parakeet (Alphabet LUT) | 1.416 | 1.013 | 0.172 | 0.177 |
| Parakeet (loop) | 1.033 | — | 0.180 | — |
| Parakeet (loop, 1T) | — | 0.602 | — | 0.208 |
| NumPy (broadcast) | — | 17.112 | — | 0.018 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.583 | 5.715 | 0.264 | 0.298 |
| pandas (eager) | — | 4.387 | — | 0.011 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.018 | 2.029 | 0.308 | 0.428 |
| pandas (eager) | — | 5.770 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.730 | 0.818 |
| Parakeet (comprehension) | 0.793 | 0.504 |
| Parakeet (par.* combinators) | 0.875 | 0.487 |
| Parakeet (par.map) | 0.811 | 0.486 |
| Parakeet (for loop) | 0.684 | 0.465 |
| Numba (parallel) | 0.397 | 1.583 |
| Faiss (IndexFlatL2) | 0.080 | 0.004 |
| SciPy (cKDTree) | 11.896 | 0.016 |
| scikit-learn (brute) | 1.383 | 0.027 |
| PyKeOps | 0.120 | 6.248 |
| PyTorch (cdist) | 0.483 | 0.029 |
| NumPy | 19.498 | 0.024 |
| JAX jit (blocked GEMM) | 0.635 | 0.278 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.340 | 0.581 |
| Parakeet (par.nn helpers) | 1.579 | 0.398 |
| Parakeet (comprehension) | 1.279 | 0.350 |
| Parakeet (par.* combinators) | 1.498 | 0.433 |
| Parakeet (for loop) | 4.472 | 0.420 |
| Numba (parallel) | 0.793 | 2.461 |
| PyKeOps | 0.268 | 5.890 |
| SciPy (cdist) | 1.713 | 0.009 |
| PyTorch (cdist) | 0.866 | 0.014 |
| NumPy | 19.240 | 0.019 |
| JAX jit (blocked GEMM) | 2.485 | 0.115 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.825 | 0.003 |
| Parakeet (comprehension) | 1.744 | 0.002 |
| Parakeet (par.* combinators) | 1.881 | 0.002 |
| Parakeet (par.map) | 1.874 | 0.002 |
| Parakeet (for loop) | 1.773 | 0.002 |
| Numba (parallel) | 4.818 | 0.004 |
| Faiss (IndexFlatL2) | 1.041 | 0.002 |
| SciPy (cKDTree) | 17.248 | 0.024 |
| scikit-learn (brute) | 21.168 | 0.024 |
| PyKeOps | 2.491 | 0.009 |
| PyTorch (cdist) | 2.379 | 0.035 |
| NumPy | 395.644 | 0.396 |
| JAX jit (blocked GEMM) | 7.108 | 0.124 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.177 | 0.006 |
| Parakeet (par.nn helpers) | 5.247 | 0.005 |
| Parakeet (comprehension) | 4.011 | 0.004 |
| Parakeet (par.* combinators) | 5.096 | 0.005 |
| Parakeet (for loop) | 22.425 | 0.022 |
| Numba (parallel) | 7.056 | 0.011 |
| PyKeOps | 5.147 | 0.011 |
| SciPy (cdist) | 99.110 | 0.105 |
| PyTorch (cdist) | 34.080 | 0.096 |
| NumPy | 451.118 | 0.485 |
| JAX jit (blocked GEMM) | 15.699 | 0.137 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.422 | 0.375 |
| Parakeet (par.nn helpers) | 2.486 | 0.373 |
| Parakeet (par.* combinators) | 16.063 | 1.216 |
| PyTorch SDPA | 0.653 | 0.007 |
| NumPy | 8.670 | 0.026 |
| JAX jit (causal SDPA) | 6.294 | 0.133 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.416 | 0.391 |
| Parakeet (par.nn helpers) | 4.778 | 0.385 |
| Parakeet (par.* combinators) | 29.599 | 0.368 |
| PyTorch (cross_entropy) | 0.556 | 0.006 |
| NumPy | 4.790 | 0.014 |
| JAX jit (blocked logsumexp) | 5.600 | 0.212 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 1.112 | 0.368 |
| Parakeet (comprehension) | 0.824 | 0.356 |
| Parakeet (NumPy broadcast) | 0.912 | 0.353 |
| Parakeet (for loop) | 0.927 | 0.362 |
| Numba (parallel) | 0.768 | 3.688 |
| Numba (serial) | 0.330 | 0.469 |
| PyTorch (scatter_add) | 0.698 | 0.001 |
| NumPy | 0.804 | 0.001 |
| JAX jit (segment sum) | 1.346 | 0.115 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.30.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`70601f358e60`](https://github.com/iskandr/parakeet/commit/70601f358e6062c43ed477fb1f8ac4cb6314b6c9).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-7SLI1RRe3HGdmEGkCyx2wa) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-e4DKTRYepGgzT3dULRcjCy) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-5pBIUFFXQz5B08RdwmFA7p) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-MohNnCkf9MRXL5rc9U6IJs) · [local_containers](https://modal.com/apps/iskandr/main/ap-1OZwzDN3RYeMFS8u3tYCty) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-KlwC3VJ0gpSxrzqnI9r0bO) · [index_networks](https://modal.com/apps/iskandr/main/ap-uDgRotV9tSqDjfcGmMckVJ) · [isovar](https://modal.com/apps/iskandr/main/ap-jDih3QkovcjkA7AZyPZM1A) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-li2zqL2UR6ViKsyX94oU0K) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-FxFoHWJsfYDRuUMR0vEXj0) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-XzSyIHOcZ05fSEOzx3MX5B) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-fK3CTe28gEQfWBJHqrnmp9) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-GqUBbmab4ltsV96ETBknGj) · [pandas](https://modal.com/apps/iskandr/main/ap-uyT2jeGNInepYWZ6ascwcc) · [torch_interop](https://modal.com/apps/iskandr/main/ap-4XUzgKn8IxUAoZlgOUWwCv) · [nanogpt](https://modal.com/apps/iskandr/main/ap-ugeuyjfgxrcJ3ayxbEjf61) · [trees](https://modal.com/apps/iskandr/main/ap-ZZ2UENSy0D006wEqW7wPQh) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-BIKTf1lszJbbsRc0i14CQo)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-HrQWMeWq0jWIFp7zLpTc0b) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-IUSxaWK3XdrMeyJkTkfXuU) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-Ujo6eGH5dmIoXlNE5KEeOh) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-eQYi3zT7FZyw1cQapFWNPa) · [local_containers](https://modal.com/apps/iskandr/main/ap-eGTJmbTbDHqqwtVycdA0L2) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-a5whGQjfKzFFMFesPQ6JPQ) · [index_networks](https://modal.com/apps/iskandr/main/ap-avrTVKjrIzoROKftz0Xz9k) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-tvZg04L43lXt7TfoeCQ2f8) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-z34fxFu9bIxPLR6BoEusWS) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-dnEfl1W2Kc3qDRmUdDVcfO) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-oAI0fUGOElJ7fknNv9Jvoh) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-Ss1WnXP8d7RDZsOEluoRIY) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-xwe23xVvaAHDSI7raMq27Z) · [torch_interop](https://modal.com/apps/iskandr/main/ap-HJG3yRozBvPrQfIxGbENHx) · [nanogpt](https://modal.com/apps/iskandr/main/ap-6vY41HsCFXAX2JlHe7fIWS) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-0BxwTOh8AWdTKjIOG66rSc)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.30.0/benchmarks)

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
| Parakeet (planned) | 0.202 | 0.538 | 0.675 | 0.468 |
| Parakeet (source order) | 214.288 | 17.923 | 1.033 | 0.215 |
| JAX jit (factored) | 0.207 | 0.821 | 0.185 | 0.146 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.180 | 0.712 | 0.454 | 0.206 |
| Parakeet (source order) | 0.722 | 0.451 | 0.357 | 0.177 |
| JAX jit (factored) | 0.153 | 0.184 | 0.153 | 0.080 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.134 | 0.335 | 0.448 | 0.216 |
| Parakeet (source order) | 0.978 | 0.872 | 0.413 | 0.194 |
| JAX jit (factored) | 0.204 | 0.399 | 0.106 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.300 | 0.957 | 0.581 | 0.189 |
| Parakeet (separate projections) | 0.341 | 0.930 | 0.555 | 0.008 |
| JAX jit (factored) | 0.330 | 3.087 | 2.938 | 0.070 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.306 | 2.297 | 0.623 | 0.490 |
| JAX jit (sorted segment reductions) | 0.416 | 4.562 | 0.290 | 0.346 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.848 | 2.140 | 0.308 | 0.201 |
| JAX jit (rolling hyperplane JVP) | 3.258 | 7.122 | 0.123 | 0.284 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.684 | 1.340 | 0.394 | 0.444 |
| JAX jit (rolling hyperplanes) | 2.789 | 3.366 | 0.195 | 0.353 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.934 | 1.912 | 0.344 | 0.662 |
| Parakeet (Arrow input) | 4.802 | 5.114 | 0.237 | 0.259 |
| pandas Categorical | — | 0.055 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.178 | 1.007 | 0.203 | 0.211 |
| JAX jit (static dictionary) | 0.197 | 0.372 | 0.095 | 0.102 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 1.167 | 0.275 | 0.481 |
| JAX jit (packed gather) | 0.200 | 0.699 | 0.095 | 0.140 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.408 | 15.236 | 0.003 | 0.554 |
| PyTorch eager | 0.209 | 2.804 | 0.001 | 0.006 |
| torch.compile | 0.228 | 0.460 | 1.020 | 2.216 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.309 | 173.328 | 13.094 | 17.916 |
| PyTorch eager | 3.320 | 32.543 | 0.005 | 0.034 |
| torch.compile | 1.535 | 13.773 | 7.104 | 7.476 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.663 | 1.438 | 1.356 | 0.615 |
| PyTorch eager | 0.041 | 0.282 | 0.103 | 0.036 |
| torch.compile | 0.056 | 0.218 | 3.491 | 18.938 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.597 | 2.621 | 2.248 | 0.857 |
| xarray with CuPy | 0.539 | — | 0.422 | — |
| xarray with NumPy | — | 3.507 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.019 | 2.586 | 0.690 | 1.240 |
| xarray with CuPy | 0.740 | — | 0.142 | — |
| xarray with NumPy | — | 9.512 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.303 | 2.528 | 0.414 | 0.343 |
| CuPy sparse | 0.422 | — | 7.755 | — |
| SciPy sparse | — | 7.126 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.507 | 2.089 | 0.417 | 0.365 |
| CuPy | 1.093 | — | 5.100 | — |
| Parakeet (Arrow batch to result) | 1.761 | 2.905 | 0.003 | 0.004 |
| NumPy | — | 0.536 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 4.594 | 34.116 | 2.106 | 1.272 |
| CuPy | 0.749 | — | 5.219 | — |
| NumPy | — | 5.383 | — | 0.009 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.914 | 1.107 | 1.288 | 1.040 |
| CuPy | 0.584 | — | 5.575 | — |
| NumPy | — | 7.523 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.347 | 1.306 | 0.889 | 0.691 |
| CuPy | 0.315 | — | 0.992 | — |
| NumPy | — | 0.742 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.245 | 1.134 | 1.256 | 0.537 |
| CuPy | 0.188 | — | 0.264 | — |
| NumPy | — | 0.559 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.378 | 2.302 | 0.789 | 0.762 |
| CuPy | 0.553 | — | 0.085 | — |
| NumPy | — | 1.376 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.216 | 0.946 | 0.292 | 0.307 |
| CuPy | 0.071 | — | 0.385 | — |
| NumPy | — | 0.467 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.238 | 0.388 | 0.209 | 0.201 |
| RDKit bulk (CPU) | 0.021 | 0.035 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 7.647 | 10.772 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 3.975 | 5.676 | 0.004 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.30.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.276 | 1.049 | 0.413 | 0.588 |
| JAX ragged_dot | 0.235 | 5.347 | 2.721 | 0.196 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 0.539 | 0.220 | 0.235 |
| CuPy | 0.344 | — | 4.589 | — |
| NumPy | — | 1.640 | — | 0.004 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.250 | 0.655 | 0.208 | 0.190 |
| CuPy | 0.205 | — | 0.168 | — |
| NumPy | — | 0.988 | — | 0.001 |

<!-- end measurements -->
