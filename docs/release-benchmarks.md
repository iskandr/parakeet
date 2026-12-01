# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.673 | 483.603 | 0.732 | 1.201 |
| Parakeet (comprehension) | 29.654 | 475.005 | 0.625 | 0.864 |
| Parakeet (par.* combinators) | 31.657 | 486.694 | 0.624 | 0.898 |
| Parakeet (par.map) | 29.660 | 479.419 | 0.262 | 0.873 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.384 | — | 0.245 | — |
| torch.compile | 17.930 | — | 6.186 | — |
| torch.compile (broadcast) | 76.646 | — | 6.912 | — |
| JAX jit | 130.417 | — | 0.364 | — |
| JAX jit (blocked GEMM) | 24.528 | 565.282 | 2.005 | 0.920 |
| Faiss (IndexFlatL2) | 18.251 | 199.781 | 0.109 | 0.206 |
| PyKeOps | 43.082 | 1,434.735 | 0.176 | 6.574 |
| Numba (parallel) | — | 2,132.639 | — | 3.328 |
| SciPy (cKDTree) | — | 5,111.684 | — | 5.143 |
| scikit-learn (brute) | — | 8,671.607 | — | 8.773 |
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
| Parakeet (NumPy style) · untiled | 6.619 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.173 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.624 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.190 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.268 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.231 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.284 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.244 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.557 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.464 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.562 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.468 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.316 | 2,736.261 | 1.902 | 3.216 |
| Parakeet (par.nn helpers) | 68.328 | 2,732.266 | 0.354 | 3.057 |
| Parakeet (comprehension) | 68.212 | 2,012.855 | 1.010 | 2.346 |
| Parakeet (par.* combinators) | 68.339 | 2,765.984 | 0.359 | 3.091 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.893 | — | 0.091 | — |
| torch.compile | 35.051 | — | 3.989 | — |
| torch.compile (broadcast) | 93.915 | — | 3.140 | — |
| JAX jit | 148.544 | — | 5.939 | — |
| JAX jit (blocked GEMM) | 49.177 | 6,272.481 | 1.634 | 6.437 |
| PyKeOps | 46.585 | 4,287.845 | 0.147 | 9.524 |
| Numba (parallel) | — | 3,523.774 | — | 4.680 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.863 | 3,072.472 | 2.320 | 3.445 |
| Parakeet (par.nn helpers) | 27.771 | 3,075.243 | 0.373 | 3.354 |
| Parakeet (par.* combinators) | 46.303 | 5,988.199 | 2.920 | 6.668 |
| CuPy | 122.901 | — | 5.405 | — |
| PyTorch SDPA | 13.176 | 179.137 | 0.070 | 0.199 |
| torch.compile | 13.397 | — | 0.120 | — |
| JAX jit | 22.575 | — | 3.654 | — |
| JAX jit (causal SDPA) | 22.595 | 2,476.554 | 0.590 | 2.583 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.504 | 15.855 | 0.468 | 0.298 |
| Parakeet (comprehension) | 13.484 | 14.948 | 0.400 | 0.295 |
| Parakeet (NumPy broadcast) | 13.491 | 15.270 | 0.300 | 0.289 |
| Parakeet (for loop) | 13.494 | 15.294 | 0.340 | 0.289 |
| CuPy | 26.350 | — | 0.931 | — |
| PyTorch (scatter_add) | 26.344 | 126.243 | 0.069 | 0.127 |
| torch.compile | 13.224 | — | 0.968 | — |
| JAX jit | 13.069 | — | 0.163 | — |
| JAX jit (segment sum) | 25.239 | 94.175 | 0.150 | 0.177 |
| Numba (parallel) | — | 32.996 | — | 1.875 |
| Numba (serial) | — | 60.259 | — | 0.674 |
| NumPy | — | 169.935 | — | 0.170 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 26.967 | 0.929 |
| Parakeet (pure BFS, multicore) | 13.235 | 1.010 |
| Parakeet (BFS->DFS, 1T) | 31.437 | 1.173 |
| Parakeet (BFS->DFS, multicore) | 14.578 | 1.216 |
| scikit-learn (HistGB) | 75.083 | 0.118 |
| LightGBM (1 tree) | 5.770 | 0.038 |
| XGBoost (hist, 1 tree) | 4.042 | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 10.854 | 0.012 |
| Parakeet (pure BFS, multicore) | 8.114 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 11.578 | 0.015 |
| Parakeet (BFS->DFS, multicore) | 7.818 | 0.007 |
| scikit-learn (HistGB) | 58.748 | 0.070 |
| LightGBM (1 tree) | 7.762 | 0.032 |
| XGBoost (hist, 1 tree) | 3.712 | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.694 | 7,661.366 | 1.585 | 8.376 |
| Parakeet (par.nn helpers) | 37.706 | 8,031.620 | 0.262 | 7.863 |
| Parakeet (par.* combinators) | 86.305 | 274,950.072 | 1.541 | 279.143 |
| CuPy | 74.907 | — | 0.629 | — |
| PyTorch (cross_entropy) | 19.599 | 475.313 | 0.022 | 0.461 |
| torch.compile | 12.747 | — | 1.795 | — |
| JAX jit | 15.159 | — | 4.924 | — |
| JAX jit (blocked logsumexp) | 21.731 | 1,453.066 | 1.302 | 1.782 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, 1.28.16 baseline → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 0.845 | 1.311 | 0.015 / 0.102 | 96 → 87 | 6.82e-05 |
| Medium | 3.562 | 4.233 | 0.006 / 0.218 | 178 → 149 | 6.7e-05 |
| Large | 14.076 | 15.540 | 0.026 / 0.272 | 307 → 193 | 5.64e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.054 | 29.432 | 0.487 | 0.135 | 0 | 0 | — |
| Parakeet functional FP32 | 4.166 | 36.434 | 11.232 | 10.044 | 7.4e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.268 | — | 15.956 | — | 7.7e-05 | — | 90 |
| Parakeet packed TF32 | 7.113 | — | 6.285 | — | 7.2e-05 | — | 124 |
| Parakeet resident TF32 | 0.933 | — | 10.548 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 0.845 | — | 7.431 | — | 7.5e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.258 | — | 15.693 | — | 7.5e-05 | — | 106 |
| torch.compile FP32 | 2.846 | 12.209 | 12.123 | 24.886 | 7.8e-08 | 1e-07 | — |
| torch.compile TF32 | 2.951 | — | 4.388 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.031 | — | 7.742 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.130 | 32.369 | 34.774 | 1.603 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.477 | — | 12.103 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.544 | 30.455 | 8.928 | 0.770 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.311 | — | 4.696 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 45.894 | — | 11.104 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 14.198 | 156.060 | 0.025 | 0.544 | 0 | 0 | — |
| Parakeet functional FP32 | 23.569 | 287.228 | 18.567 | 22.815 | 2.2e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 6.749 | — | 15.103 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.508 | — | 9.738 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 4.763 | — | 26.219 | — | 7.6e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 3.562 | — | 17.407 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 8.435 | — | 21.484 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.275 | 117.762 | 9.238 | 11.487 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.805 | — | 7.146 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.999 | — | 7.924 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.554 | 239.562 | 49.671 | 1.235 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.033 | — | 16.126 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.296 | 233.210 | 14.215 | 1.110 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.233 | — | 6.440 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 290.733 | — | 26.977 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.317 | 787.630 | 0.061 | 1.740 | 0 | 0 | — |
| Parakeet functional FP32 | 102.687 | 1,313.317 | 38.217 | 46.457 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 23.762 | — | 32.553 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 151.896 | — | 18.826 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.688 | — | 49.949 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 14.076 | — | 33.497 | — | 8.2e-05 (4 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 27.596 | — | 44.118 | — | 8.2e-05 (5 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.410 | 512.684 | 13.800 | 14.912 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.774 | — | 10.046 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.653 | — | 8.974 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.126 | 973.598 | 46.834 | 2.199 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.651 | — | 17.579 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 42.963 | 973.507 | 16.238 | 2.120 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.540 | — | 7.536 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,325.898 | — | 50.326 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.015 | 0.761 |
| Parakeet TF32 PTX | 8.690 | 38.608 |
| Parakeet TF32 NVRTC | 8.244 | 37.422 |
| Parakeet TF32 nvcc | 8.409 | 37.110 |
| torch.compile FP32 | 10.077 | 16.087 |
| torch.compile TF32 | 6.082 | 9.343 |
| torch.compile SDPA TF32 | 6.268 | 9.805 |
| JAX jit FP32 | 11.737 | 62.125 |
| JAX jit TF32 | 8.572 | 20.471 |
| JAX tuned (QKV + SDPA) FP32 | 11.035 | 17.954 |
| JAX tuned (QKV + SDPA) TF32 | 5.892 | 8.132 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.567 | 1,237.483 | 0.476 | 3.050 |
| Parakeet (2D comprehension) | 24.853 | 1,014.511 | 0.342 | 1.234 |
| PyTorch (CUDA eager) | 301.882 | — | 0.417 | — |
| PyTorch (CUDA torch.compile) | 19.287 | — | 98.976 | — |
| JAX (CUDA jit) | 24.775 | — | 6.089 | — |
| Numba (parallel) | — | 1,052.079 | — | 1.877 |
| PyTorch (shifted stencil) | — | 15,753.523 | — | 15.628 |
| JAX (jit shifted stencil) | — | 1,912.814 | — | 2.942 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 50.348 | 755.645 | 2.032 | 1.222 |
| Parakeet (online parfor, O(N) mem) | 1,173.379 | 1,158.828 | 1.492 | 1.404 |
| PyTorch (CUDA eager) | 46.467 | — | 0.298 | — |
| PyTorch (CUDA torch.compile) | 16.042 | — | 25.351 | — |
| JAX (CUDA jit) | 12.337 | — | 2.994 | — |
| SciPy (cdist + logsumexp) | — | 22,591.521 | — | 22.895 |
| Numba (parallel online) | — | 1,173.305 | — | 3.224 |
| PyTorch (cdist + logsumexp) | — | 2,983.977 | — | 2.996 |
| JAX (jit + logsumexp) | — | 1,097.307 | — | 1.292 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.353 | 614.373 | 0.278 | 0.839 |
| Parakeet (NumPy vectorized) | 9.571 | 600.337 | 0.494 | 1.071 |
| PyTorch (CUDA eager) | 874.601 | — | 0.875 | — |
| JAX (CUDA jit) | 34.730 | — | 0.177 | — |
| NumPy (vectorized RK4) | — | 68,630.931 | — | 48.912 |
| Numba (parallel) | — | 616.796 | — | 1.324 |
| PyTorch (vectorized RK4) | — | 10,775.485 | — | 10.011 |
| JAX (jit + fori_loop) | — | 6,154.341 | — | 5.754 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,886.289 | 728.043 | 1.726 | 1.071 |
| Parakeet (par.value_and_grad) | 75.784 | 2,643.608 | 0.809 | 3.007 |
| Parakeet (closed-form grad) | 73.940 | 2,411.117 | 0.776 | 2.833 |
| PyTorch (CUDA autograd) | 35.187 | — | 0.092 | — |
| JAX (CUDA jit + value_and_grad) | 31.397 | — | 0.400 | — |
| NumPy (vectorized GD) | — | 2,600.069 | — | 2.566 |
| Numba (parallel) | — | 760.155 | — | 2.103 |
| PyTorch (autograd GD) | — | 5,892.807 | — | 4.985 |
| JAX (jit + value_and_grad) | — | 4,167.213 | — | 4.362 |
| scikit-learn (L-BFGS solver) | — | 639.141 | — | 0.610 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.421 | 27.211 | 0.335 | 0.630 |
| JAX (sorted segment sum) | 6.617 | — | 0.164 | — |
| Parakeet (comprehension) | — | 20.030 | — | 0.304 |
| Parakeet (loop, 1T) | — | 24.678 | — | 0.311 |
| SciPy (scipy.sparse CSR) | — | 54.567 | — | 0.063 |
| Numba (parallel) | — | 37.995 | — | 1.082 |
| PyTorch (sparse CSR mm) | — | 22.950 | — | 0.055 |
| JAX (jit segment_sum) | — | 189.837 | — | 0.397 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.539 | 1.969 | 0.350 | 0.460 |
| JAX (batched anti-diagonals) | 4.495 | — | 0.134 | — |
| Parakeet (loop, 1T) | — | 27.186 | — | 0.240 |
| Numba (parallel) | — | 2.570 | — | 0.948 |
| NumPy (anti-diagonal batched) | — | 993.854 | — | 1.052 |
| PyTorch (anti-diagonal batched) | — | 171.063 | — | 0.171 |
| JAX (vmap + lax.scan) | — | 48.309 | — | 0.397 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.243 | 2.855 | 0.389 | 0.280 |
| JAX (jit + lax.scan) | 3.238 | 55.043 | 0.141 | 0.288 |
| NumPy (batched vectorized) | — | 352.422 | — | 0.367 |
| Numba (parallel) | — | 3.310 | — | 1.506 |
| PyTorch (batched vectorized) | — | 76.949 | — | 0.079 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.489 | 20.783 | 0.382 | 2.185 |
| Parakeet (par.map) | 0.401 | — | 0.276 | — |
| Parakeet (comprehension) | 0.428 | 17.558 | 0.270 | 0.241 |
| PyTorch (torch.compile) | 0.141 | — | 3.192 | — |
| PyTorch (eager) | 0.667 | — | 0.059 | — |
| JAX (jit) | 0.373 | — | 0.201 | — |
| Parakeet (par operators) | — | 14.061 | — | 0.237 |
| Parakeet (loop, 1T) | — | 17.368 | — | 0.232 |
| NumPy (broadcast) | — | 159.789 | — | 0.199 |
| Numba (parallel) | — | 3.808 | — | 1.002 |
| Numba (1T) | — | 86.896 | — | 0.374 |
| PyTorch (CPU) | — | 42.166 | — | 0.114 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.225 | — | 0.284 | — |
| Parakeet (comprehension) | 0.232 | 3.632 | 0.286 | 0.211 |
| JAX (jit) | 4.356 | — | 0.139 | — |
| Parakeet (par operators) | — | 3.892 | — | 0.230 |
| Parakeet (loop, 1T) | — | 89.823 | — | 0.268 |
| NumPy (vectorized) | — | 1,279.791 | — | 1.088 |
| Numba (parallel) | — | 7.207 | — | 0.660 |
| Numba (1T) | — | 87.863 | — | 0.311 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.139 | — | 0.250 | — |
| Parakeet (NumPy) | 2.355 | 20.356 | 1.788 | 0.568 |
| Parakeet (comprehension) | 8.555 | 3.773 | 1.783 | 0.269 |
| PyTorch (torch.compile) | 0.414 | — | 1.181 | — |
| JAX (jit) | 0.486 | — | 1.410 | — |
| Parakeet (par operators) | — | 2.860 | — | 0.219 |
| Parakeet (loop, 1T) | — | 63.851 | — | 0.306 |
| NumPy (broadcast) | — | 1,059.679 | — | 1.058 |
| Numba (parallel) | — | 3.990 | — | 0.603 |
| PyTorch (broadcast) | — | 115.792 | — | 0.095 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.991 | 15.935 | 0.532 | 0.462 |
| Parakeet (par.parfor) | 24.252 | — | 0.330 | — |
| Parakeet (comprehension) | 0.788 | 22.326 | 0.345 | 0.387 |
| PyTorch (torch.compile) | 0.293 | — | 4.275 | — |
| JAX (jit) | 2.168 | — | 0.069 | — |
| Parakeet (par operators) | — | 10.380 | — | 0.321 |
| Parakeet (loop, 1T) | — | 59.973 | — | 0.373 |
| NumPy (slicing) | — | 27.613 | — | 0.032 |
| Numba (parallel) | — | 9.092 | — | 0.587 |
| PyTorch (conv2d) | — | 49.933 | — | 0.086 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.469 | — | 0.270 | — |
| JAX (associative_scan) | 0.856 | — | 1.480 | — |
| Parakeet (parallel scan) | — | 18.255 | — | 0.252 |
| Parakeet (SciPy lfilter) | — | 2.617 | — | 0.264 |
| Parakeet (1T) | — | 36.082 | — | 0.218 |
| SciPy (lfilter) | — | 62.709 | — | 0.067 |
| Numba (1T) | — | 20.813 | — | 0.171 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.144 | 13.846 | 0.769 | 0.536 |
| Parakeet (comprehension) | 4.150 | 13.933 | 0.665 | 0.570 |
| PyTorch (torch.compile) | 0.480 | — | 1.969 | — |
| JAX (jit) | 1.025 | — | 0.457 | — |
| Parakeet (loop, 1T) | — | 327.427 | — | 0.880 |
| NumPy (matmul + add.at) | — | 143.984 | — | 0.147 |
| Numba (parallel) | — | 13.395 | — | 3.419 |
| PyTorch (cdist + scatter) | — | 19.037 | — | 0.045 |
| scikit-learn (KMeans, 1 iter) | — | 59.627 | — | 0.115 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 1.043 | — | 0.590 |
| Parakeet (Myers, 1T) | — | 4.311 | — | 0.222 |
| Parakeet (naive DP, multicore) | — | 4.409 | — | 0.273 |
| edlib (C++ Myers) | — | 6.958 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.708 | — | 0.005 |
| Numba (parallel) | — | 0.804 | — | 2.430 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.659 | — | 1.362 | — |
| PyTorch (torch.compile float32) | 0.768 | — | 2.831 | — |
| Parakeet (tiled, multicore) | — | 26.221 | — | 2.571 |
| Parakeet (tiled, 1T) | — | 53.864 | — | 0.453 |
| Parakeet (naive loop, 1T) | — | 67.174 | — | 0.252 |
| RDKit (C++ BulkTanimoto) | — | 292.538 | — | 0.291 |
| Numba (parallel) | — | 3.964 | — | 0.967 |
| SciPy (cdist jaccard) | — | 7,424.457 | — | 7.402 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.993 | 8.296 | 0.839 | 0.038 |
| Parakeet (par.map, multicore) | — | 1.575 | — | 3.307 |
| Parakeet (comprehension, multicore) | — | 1.616 | — | 3.141 |
| Parakeet (naive loop, 1T) | — | 15.734 | — | 2.015 |
| NumPy (batched SVD) | — | 26.843 | — | 0.027 |
| Biotite (batched f32) | — | 27.722 | — | 0.028 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 19.279 | — | 0.466 | — |
| PyTorch (scatter_add) | 0.907 | — | 0.046 | — |
| Parakeet (scatter, multicore) | — | 21.238 | — | 0.389 |
| Parakeet (scatter, 1T) | — | 25.235 | — | 0.241 |
| Parakeet (naive loop, 1T) | — | 23.942 | — | 0.501 |
| NumPy (6× bincount) | — | 84.446 | — | 0.092 |
| Numba (1T) | — | 10.191 | — | 0.284 |
| Numba (parallel) | — | 49.521 | — | 3.290 |
| PyTorch (scatter) | — | 32.584 | — | 0.033 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.268 | 1.895 | 0.655 | 0.386 |
| Parakeet (par.parfor) | 0.264 | 1.581 | 0.400 | 0.310 |
| Parakeet (NumPy) | 0.500 | 8.387 | 2.998 | 3.038 |
| PyTorch (torch.compile) | 0.104 | — | 2.659 | — |
| JAX (jit) | 0.283 | — | 0.448 | — |
| Parakeet (loop, 1T) | — | 10.327 | — | 0.310 |
| NumPy (broadcast) | — | 38.842 | — | 0.045 |
| Biotite (dihedral) | — | 44.099 | — | 0.045 |
| Numba (parallel) | — | 1.639 | — | 1.035 |
| PyTorch (vectorized) | — | 14.441 | — | 0.038 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.717 | — | 0.460 | — |
| Parakeet (filter_pairs) | 2.044 | — | 0.391 | — |
| PyTorch (cdist + nonzero) | 0.896 | — | 0.035 | — |
| Parakeet (cell list, multicore) | — | 1.908 | — | 0.805 |
| Parakeet (filtered comprehension) | — | 2.724 | — | 0.315 |
| Parakeet (par.filter_pairs) | — | 3.629 | — | 0.291 |
| Parakeet (loop, 1T) | — | 14.691 | — | 0.290 |
| SciPy (cKDTree.query_pairs) | — | 5.499 | — | 0.006 |
| Biotite (CellList) | — | 8.103 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.497 | — | 1.569 |
| SciPy (cdist full matrix) | — | 115.323 | — | 0.115 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.222 | 0.509 |
| Parakeet (traceback, multicore) | 1.820 | 0.602 |
| Parakeet (traceback, 1T) | 14.181 | 0.541 |
| Biopython (C PairwiseAligner) | 14.512 | 0.016 |
| Biotite (Cython align_optimal) | 22.628 | 0.024 |
| parasail (C SIMD) | 12.197 | 0.012 |
| Numba (parallel) | 1.355 | 1.431 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 2.065 | 0.592 |
| Parakeet (c, 1T) | 9.773 | 0.533 |
| minimap2 (mappy, multithreaded) | 118.068 | 0.124 |
| minimap2 (mappy, 1T) | 1,231.528 | 1.224 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 165.452 | 0.619 |
| Parakeet (read comprehension) | 173.282 | 0.963 |
| Parakeet (rolling loop, 1T) | 590.985 | 0.986 |
| Numba (parallel rolling) | 508.041 | 4.039 |
| Biotite (KmerAlphabet) | 6,838.297 | 11.457 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.664 | 0.765 |
| Parakeet (k-mer + EM, multicore) | 135.166 | 0.703 |
| Parakeet (rolling EC + EM, 1T) | 74.462 | 0.693 |
| salmon quant (C++ CLI, multithreaded) | 1,010.300 | 1.011 |
| minimap2 (mappy, multithreaded) + EM | 3,263.860 | 3.309 |
| Numba (parallel EC + EM) | 73.709 | 5.006 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.967 | 1.702 |
| Parakeet (1T) | 24.387 | 0.027 |
| Numba (parallel, 32T) | 10.664 | 12.623 |
| isovar (openvax Python) | 15,288.338 | 15.176 |
| Python (pure reference) | 2,357.898 | 2.363 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.814 | 0.611 |
| Parakeet (pandas, dense keys) | 3.627 | 0.958 |
| Parakeet (SeriesGroupBy .agg) | 3.472 | 0.695 |
| Parakeet (pandas, dynamic keys) | 62.832 | 1.038 |
| Parakeet (direct pd.DataFrame) | 59.858 | 0.078 |
| pandas (eager) | 23.990 | 0.031 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 49.797 | 0.792 |
| Parakeet (direct pd.DataFrame) | 79.505 | 0.083 |
| pandas (eager) | 16.381 | 0.030 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.668 | 0.969 |
| Parakeet (direct pd.DataFrame) | 19.022 | 0.029 |
| pandas (eager) | 8.020 | 0.016 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.572 | 0.357 |
| Parakeet (direct pd.DataFrame) | 6.578 | 0.008 |
| pandas (eager) | 4.874 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.262 | 0.558 |
| Parakeet (direct pd.Series) | 13.169 | 0.016 |
| pandas (eager) | 30.727 | 0.040 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 20.965 | 0.572 |
| Parakeet (direct pd.Series) | 22.036 | 0.023 |
| pandas (eager) | 36.181 | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.714 | 0.493 |
| pandas (eager, object str) | 18.150 | 0.022 |
| Parakeet (direct pd.Series Arrow) | 2.270 | 0.002 |
| pandas (eager, pyarrow str) | 18.608 | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.826 | 0.651 |
| Parakeet (direct pd.Series Float64) | 13.107 | 0.014 |
| pandas (eager) | 27.234 | 0.038 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.671 | 0.403 |
| Parakeet (direct pd.DataFrame) | 8.695 | 0.010 |
| pandas (eager) | 26.098 | 0.035 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.517 | 0.230 |
| Python class + NumPy (eager) | 1.467 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.316 | 0.232 |
| Parakeet (Alphabet LUT) | 1.328 | 0.190 |
| Parakeet (loop, 1T) | 2.755 | 0.164 |
| NumPy (broadcast) | 14.514 | 0.014 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.615 | 0.644 |
| Parakeet (comprehension) | 0.733 | 0.400 |
| Parakeet (par.* combinators) | 0.663 | 0.386 |
| Parakeet (par.map) | 0.597 | 0.373 |
| Parakeet (for loop) | 0.782 | 0.397 |
| Numba (parallel) | 0.374 | 1.043 |
| Faiss (IndexFlatL2) | 0.059 | 0.003 |
| SciPy (cKDTree) | 8.541 | 0.010 |
| scikit-learn (brute) | 1.132 | 0.018 |
| PyKeOps | 0.108 | 4.823 |
| PyTorch (cdist) | 0.268 | 0.011 |
| NumPy | 11.464 | 0.014 |
| JAX jit (blocked GEMM) | 1.320 | 0.172 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.543 | 0.434 |
| Parakeet (par.nn helpers) | 1.565 | 0.322 |
| Parakeet (comprehension) | 0.884 | 0.273 |
| Parakeet (par.* combinators) | 1.715 | 0.321 |
| Parakeet (for loop) | 5.893 | 0.315 |
| Numba (parallel) | 0.721 | 1.521 |
| PyKeOps | 0.263 | 4.788 |
| SciPy (cdist) | 1.448 | 0.006 |
| PyTorch (cdist) | 0.343 | 0.006 |
| NumPy | 12.000 | 0.012 |
| JAX jit (blocked GEMM) | 1.945 | 0.090 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.612 | 0.003 |
| Parakeet (comprehension) | 1.661 | 0.001 |
| Parakeet (par.* combinators) | 1.563 | 0.002 |
| Parakeet (par.map) | 1.437 | 0.001 |
| Parakeet (for loop) | 1.680 | 0.002 |
| Numba (parallel) | 5.148 | 0.005 |
| Faiss (IndexFlatL2) | 1.055 | 0.004 |
| SciPy (cKDTree) | 15.973 | 0.020 |
| scikit-learn (brute) | 14.873 | 0.016 |
| PyKeOps | 2.576 | 0.006 |
| PyTorch (cdist) | 1.193 | 0.007 |
| NumPy | 556.821 | 0.562 |
| JAX jit (blocked GEMM) | 4.900 | 0.087 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.662 | 0.006 |
| Parakeet (par.nn helpers) | 5.969 | 0.006 |
| Parakeet (comprehension) | 4.286 | 0.005 |
| Parakeet (par.* combinators) | 5.926 | 0.006 |
| Parakeet (for loop) | 26.436 | 0.027 |
| Numba (parallel) | 6.971 | 0.007 |
| PyKeOps | 7.522 | 0.010 |
| SciPy (cdist) | 102.311 | 0.097 |
| PyTorch (cdist) | 1.476 | 0.096 |
| NumPy | 606.535 | 0.608 |
| JAX jit (blocked GEMM) | 11.234 | 0.134 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.146 | 0.303 |
| Parakeet (par.nn helpers) | 2.335 | 0.301 |
| Parakeet (par.* combinators) | 8.350 | 0.975 |
| PyTorch SDPA | 0.301 | 0.003 |
| NumPy | 4.934 | 0.007 |
| JAX jit (causal SDPA) | 2.978 | 0.136 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.233 | 0.295 |
| Parakeet (par.nn helpers) | 2.430 | 0.298 |
| Parakeet (par.* combinators) | 7.097 | 0.254 |
| PyTorch (cross_entropy) | 0.202 | 0.001 |
| NumPy | 2.395 | 0.005 |
| JAX jit (blocked logsumexp) | 2.783 | 0.147 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.681 | 0.282 |
| Parakeet (comprehension) | 0.608 | 0.294 |
| Parakeet (NumPy broadcast) | 0.525 | 0.286 |
| Parakeet (for loop) | 0.686 | 0.264 |
| Numba (parallel) | 0.747 | 2.072 |
| Numba (serial) | 0.323 | 0.350 |
| PyTorch (scatter_add) | 0.868 | 0.002 |
| NumPy | 0.968 | 0.001 |
| JAX jit (segment sum) | 0.962 | 0.079 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

The first 32-core projection run on this revision exceeded the FP64 reference tolerance on a subset of its 1,024 rows. A fresh allocation passed with the same revision, seed and tolerances. In a separate ten-call diagnostic, the largest absolute discrepancy across Parakeet, eager PyTorch and compiled PyTorch was 6.9 × 10⁻⁸. The CPU bundle retains the rejected run and its mismatch coordinates. The intermittent discrepancy remains unexplained.

Each worker checked out the measured v1.29.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`fb311f141de8`](https://github.com/iskandr/parakeet/commit/fb311f141de86054e2b72e7955be1a834caf2d96).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-cTO76wCc8PWeSUaBQF6qT5) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-cizqOnFgYCv4Vhz1gn0Uts) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-nIVcAxEfNwRzmrugrOIxMW) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-NpXkONe2Galm4PmrNdkzQy) · [local_containers](https://modal.com/apps/iskandr/main/ap-lbHDkV5LOIXX81BFfvrEWl) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-sE5mfMRk73CEH7flGO5aMN) · [index_networks](https://modal.com/apps/iskandr/main/ap-tSd58ZWE8SpM8vjFEnya0s) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-0b0FBetLkLVV0Oa4nVSmSp) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-5DG5KYhXwkmkndhE3lT9HK) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-hw4x5lBfDEERqpBbFgq9ij) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-xFXv8Aba3DbJD8ZYZroyjT) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-FreAmmzG7iV9gAfuXep0Q2) · [torch_interop](https://modal.com/apps/iskandr/main/ap-3XmVhTjaA76XwIzYvo7qkN) · [nanogpt](https://modal.com/apps/iskandr/main/ap-NGP0JAiWQrzyGujoa3CDki) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-P57uyi1s7JlqcEweLus0iO)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-8HAocJIFjifRDahqXd5a4u) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-5cBMOfgyX3HQbMYQKfgqu2) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-pvoCWRwCS8CETjzEyWScGp) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-qnU1MQjb4FJ5MrzZ7JhfnF) · [local_containers](https://modal.com/apps/iskandr/main/ap-MkCZD66kfnxSWBaYQhQ8d4) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-dSIbGBYT00ec85YAmuQuP5) · [index_networks](https://modal.com/apps/iskandr/main/ap-K8CmqxRlb33qcstQ34qA7M) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-HCRHPb92uIZuIeRvYtr1dH) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-Hx1KTqTyBtVJOCMNe7PGOn) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-nepTacBeRs4SnP4tYWe7p3) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-khA8QnTRkZgZEFtd9tWXGQ) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-w5T8S3A1Zec0Fz5sNXIip1) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-M2UoHmExZ5s1dChLpHGyeX) · [torch_interop](https://modal.com/apps/iskandr/main/ap-3PJklfXCCbB1l2JDrqpLqN) · [nanogpt](https://modal.com/apps/iskandr/main/ap-jrDny6wJlzFk4eNJkqh2M7) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-d4dP7d7BS7CTzOxccqpL31)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.1/benchmarks)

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
| Parakeet (planned) | 0.215 | 0.544 | 0.746 | 0.496 |
| Parakeet (source order) | 213.567 | 21.045 | 1.137 | 0.218 |
| JAX jit (factored) | 0.198 | 0.740 | 0.225 | 0.326 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.188 | 0.758 | 0.505 | 0.203 |
| Parakeet (source order) | 0.728 | 0.513 | 0.405 | 0.178 |
| JAX jit (factored) | 0.164 | 0.183 | 0.219 | 0.083 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.155 | 0.442 | 0.499 | 0.215 |
| Parakeet (source order) | 0.990 | 0.877 | 0.470 | 0.206 |
| JAX jit (factored) | 0.215 | 0.492 | 0.123 | 0.074 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.304 | 1.095 | 0.690 | 0.188 |
| Parakeet (separate projections) | 0.360 | 1.083 | 0.717 | 0.010 |
| JAX jit (factored) | 0.391 | 2.890 | 4.071 | 0.066 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.395 | 3.120 | 0.774 | 0.646 |
| JAX jit (sorted segment reductions) | 0.642 | 6.131 | 0.462 | 0.487 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.729 | 0.990 | 0.483 | 0.414 |
| JAX jit (rolling hyperplanes) | 3.385 | 1.614 | 0.246 | 0.247 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.005 | 1.545 | 0.464 | 0.392 |
| Parakeet (Arrow input) | 4.681 | 4.675 | 0.310 | 0.168 |
| pandas Categorical | — | 0.096 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.222 | 1.007 | 0.266 | 0.136 |
| JAX jit (static dictionary) | 0.237 | 0.578 | 0.105 | 0.086 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.300 | 1.729 | 0.392 | 0.392 |
| JAX jit (packed gather) | 0.356 | 0.538 | 0.136 | 0.119 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.859 | 13.931 | 0.008 | 0.539 |
| PyTorch eager | 0.379 | 3.274 | 0.001 | 0.005 |
| torch.compile | 0.371 | 0.509 | 1.285 | 2.099 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.687 | 1.534 | 1.615 | 0.510 |
| PyTorch eager | 0.052 | 0.328 | 0.120 | 0.024 |
| torch.compile | 0.112 | 0.262 | 4.543 | 18.058 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.569 | 2.399 | 2.108 | 0.776 |
| xarray with CuPy | 0.535 | — | 0.352 | — |
| xarray with NumPy | — | 3.444 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.037 | 2.803 | 0.628 | 1.148 |
| xarray with CuPy | 0.725 | — | 0.130 | — |
| xarray with NumPy | — | 9.458 | — | 0.017 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.357 | 2.276 | 0.452 | 0.344 |
| CuPy sparse | 0.597 | — | 9.741 | — |
| SciPy sparse | — | 7.292 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.738 | 2.062 | 0.604 | 0.361 |
| CuPy | 1.635 | — | 6.306 | — |
| Parakeet (Arrow batch to result) | 4.202 | 3.487 | 0.005 | 0.003 |
| NumPy | — | 0.575 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 8.662 | 16.245 | 2.713 | 0.896 |
| CuPy | 0.942 | — | 7.336 | — |
| NumPy | — | 3.698 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.958 | 1.166 | 1.398 | 1.081 |
| CuPy | 0.823 | — | 6.242 | — |
| NumPy | — | 8.564 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.412 | 1.152 | 0.973 | 0.664 |
| CuPy | 0.500 | — | 1.136 | — |
| NumPy | — | 0.769 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.341 | 0.957 | 1.696 | 0.480 |
| CuPy | 0.298 | — | 0.336 | — |
| NumPy | — | 0.581 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.481 | 1.907 | 0.959 | 0.731 |
| CuPy | 0.835 | — | 0.102 | — |
| NumPy | — | 1.334 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.269 | 0.883 | 0.349 | 0.283 |
| CuPy | 0.119 | — | 0.416 | — |
| NumPy | — | 0.561 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.331 | 0.395 | 0.229 | 0.223 |
| RDKit bulk (CPU) | 0.025 | 0.040 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.925 | 13.104 | 0.009 | 0.013 |
| RDKit parse and bulk (CPU) | 5.144 | 7.481 | 0.005 | 0.009 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.281 | 0.575 | 0.424 | 0.531 |
| CuPy | 0.423 | — | 6.462 | — |
| NumPy | — | 6.992 | — | 0.012 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.282 | 0.426 | 0.269 | 0.195 |
| CuPy | 0.258 | — | 0.224 | — |
| NumPy | — | 0.993 | — | 0.001 |

<!-- end measurements -->
