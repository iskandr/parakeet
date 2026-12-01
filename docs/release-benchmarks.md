# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.840 | 473.165 | 0.948 | 1.238 |
| Parakeet (comprehension) | 29.829 | 468.972 | 0.816 | 0.957 |
| Parakeet (par.* combinators) | 31.836 | 459.956 | 0.825 | 0.951 |
| Parakeet (par.map) | 29.863 | 465.525 | 0.322 | 0.899 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.637 | — | 0.344 | — |
| torch.compile | 17.749 | — | 9.211 | — |
| torch.compile (broadcast) | 73.953 | — | 7.134 | — |
| JAX jit | 130.517 | — | 0.433 | — |
| JAX jit (blocked GEMM) | 24.650 | 794.991 | 2.721 | 1.042 |
| Faiss (IndexFlatL2) | 18.440 | 1,999.443 | 0.144 | 2.099 |
| PyKeOps | 43.212 | 1,261.487 | 0.213 | 9.779 |
| Numba (parallel) | — | 1,831.979 | — | 3.180 |
| SciPy (cKDTree) | — | 3,169.639 | — | 3.404 |
| scikit-learn (brute) | — | 10,547.390 | — | 11.661 |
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
| Parakeet (NumPy style) · untiled | 7.973 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.234 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.981 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.269 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.532 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.309 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.557 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.337 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.479 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.699 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.474 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.589 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.545 | 2,014.800 | 2.706 | 2.689 |
| Parakeet (par.nn helpers) | 68.591 | 1,922.147 | 0.446 | 2.549 |
| Parakeet (comprehension) | 68.287 | 1,483.764 | 1.411 | 1.764 |
| Parakeet (par.* combinators) | 68.714 | 1,988.886 | 0.455 | 2.256 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.032 | — | 0.097 | — |
| torch.compile | 34.811 | — | 5.093 | — |
| torch.compile (broadcast) | 91.213 | — | 3.974 | — |
| JAX jit | 148.631 | — | 9.792 | — |
| JAX jit (blocked GEMM) | 49.338 | 4,779.504 | 2.220 | 7.122 |
| PyKeOps | 46.983 | 2,589.727 | 0.174 | 9.195 |
| Numba (parallel) | — | 2,608.812 | — | 4.653 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.027 | 3,102.489 | 3.357 | 3.633 |
| Parakeet (par.nn helpers) | 27.941 | 3,062.086 | 0.484 | 3.468 |
| Parakeet (par.* combinators) | 47.253 | 6,076.778 | 4.260 | 7.015 |
| CuPy | 123.405 | — | 6.918 | — |
| PyTorch SDPA | 15.211 | 241.533 | 0.109 | 0.254 |
| torch.compile | 12.914 | — | 0.169 | — |
| JAX jit | 22.462 | — | 4.119 | — |
| JAX jit (causal SDPA) | 22.439 | 2,184.194 | 0.714 | 2.420 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.626 | 17.021 | 0.585 | 0.345 |
| Parakeet (comprehension) | 13.616 | 17.354 | 0.534 | 0.337 |
| Parakeet (NumPy broadcast) | 13.621 | 18.640 | 0.394 | 0.327 |
| Parakeet (for loop) | 13.585 | 19.656 | 0.450 | 0.328 |
| CuPy | 26.411 | — | 1.250 | — |
| PyTorch (scatter_add) | 26.428 | 74.291 | 0.093 | 0.076 |
| torch.compile | 13.288 | — | 1.216 | — |
| JAX jit | 16.151 | — | 0.213 | — |
| JAX jit (segment sum) | 25.401 | 68.487 | 0.189 | 0.179 |
| Numba (parallel) | — | 18.990 | — | 2.713 |
| Numba (serial) | — | 46.017 | — | 0.801 |
| NumPy | — | 133.249 | — | 0.138 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 12.869 | 0.617 |
| Parakeet (pure BFS, multicore) | 12.419 | 0.676 |
| Parakeet (BFS->DFS, 1T) | 11.845 | 0.740 |
| Parakeet (BFS->DFS, multicore) | 13.683 | 0.771 |
| scikit-learn (HistGB) | 68.651 | 0.086 |
| LightGBM (1 tree) | 3.307 | 0.028 |
| XGBoost (hist, 1 tree) | 2.086 | 0.011 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 5.644 | 0.006 |
| Parakeet (pure BFS, multicore) | 5.909 | 0.006 |
| Parakeet (BFS->DFS, 1T) | 6.131 | 0.006 |
| Parakeet (BFS->DFS, multicore) | 5.881 | 0.007 |
| scikit-learn (HistGB) | 66.977 | 0.062 |
| LightGBM (1 tree) | 5.263 | 0.020 |
| XGBoost (hist, 1 tree) | 2.414 | 0.014 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.049 | 9,654.926 | 2.296 | 11.379 |
| Parakeet (par.nn helpers) | 37.801 | 11,005.634 | 0.329 | 11.373 |
| Parakeet (par.* combinators) | 87.248 | 156,859.324 | 2.068 | 153.270 |
| CuPy | 75.034 | — | 0.842 | — |
| PyTorch (cross_entropy) | 19.553 | 849.665 | 0.023 | 0.871 |
| torch.compile | 12.608 | — | 2.421 | — |
| JAX jit | 16.260 | — | 5.524 | — |
| JAX jit (blocked logsumexp) | 21.685 | 1,940.490 | 1.700 | 2.253 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, 1.28.16 baseline → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.045 | 1.777 | 0.006 / 0.330 | 96 → 87 | 6.56e-05 |
| Medium | 4.276 | 5.669 | 0.008 / 0.176 | 178 → 149 | 6.67e-05 |
| Large | 13.857 | 16.882 | 1.957 / 1.625 | 307 → 193 | 5.59e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.081 | 40.905 | 0.627 | 0.162 | 0 | 0 | — |
| Parakeet functional FP32 | 4.789 | 44.442 | 12.648 | 11.548 | 9e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.650 | — | 16.730 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 8.362 | — | 7.015 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 1.120 | — | 12.188 | — | 7.4e-05 | — | 89 |
| Parakeet tuned TF32 | 1.045 | — | 8.914 | — | 7.3e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.623 | — | 16.941 | — | 7.7e-05 | — | 106 |
| torch.compile FP32 | 3.052 | 17.716 | 13.989 | 29.621 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 3.175 | — | 5.109 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 3.273 | — | 8.387 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.908 | 36.646 | 37.263 | 1.770 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.127 | — | 12.639 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.244 | 34.738 | 9.653 | 0.891 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.777 | — | 5.223 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 46.582 | — | 11.915 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.175 | 207.893 | 0.032 | 0.528 | 0 | 0 | — |
| Parakeet functional FP32 | 23.525 | 342.395 | 22.083 | 28.195 | 2.1e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.793 | — | 17.754 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 47.844 | — | 11.792 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.720 | — | 32.425 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.276 | — | 20.748 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.598 | — | 23.940 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.323 | 174.121 | 10.607 | 14.599 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.177 | — | 8.181 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 5.386 | — | 8.793 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.992 | 299.944 | 49.439 | 1.521 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.768 | — | 16.451 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.159 | 284.749 | 15.337 | 1.359 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.669 | — | 6.812 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 344.140 | — | 28.928 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.119 | 1,057.649 | 0.074 | 2.407 | 0 | 0 | — |
| Parakeet functional FP32 | 101.967 | 1,601.617 | 43.693 | 52.830 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 23.520 | — | 36.884 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 149.351 | — | 19.884 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.863 | — | 61.995 | — | 7.7e-05 (4 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 13.857 | — | 38.605 | — | 8.1e-05 (4 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 28.620 | — | 48.669 | — | 8.1e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.130 | 735.145 | 15.400 | 18.472 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.127 | — | 11.438 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.006 | — | 10.075 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.385 | 1,165.487 | 48.586 | 2.562 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.899 | — | 18.237 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.672 | 1,197.864 | 16.630 | 2.494 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.882 | — | 8.214 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,690.478 | — | 57.802 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.2/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 19.491 | 0.920 |
| Parakeet TF32 PTX | 10.029 | 49.437 |
| Parakeet TF32 NVRTC | 10.510 | 44.082 |
| Parakeet TF32 nvcc | 9.641 | 43.834 |
| torch.compile FP32 | 8.550 | 21.000 |
| torch.compile TF32 | 8.251 | 12.259 |
| torch.compile SDPA TF32 | 8.021 | 12.425 |
| JAX jit FP32 | 12.407 | 72.822 |
| JAX jit TF32 | 7.486 | 24.166 |
| JAX tuned (QKV + SDPA) FP32 | 11.482 | 21.599 |
| JAX tuned (QKV + SDPA) TF32 | 5.603 | 9.358 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.062 | 1,242.495 | 0.415 | 2.544 |
| Parakeet (2D comprehension) | 25.451 | 1,089.425 | 0.321 | 1.286 |
| PyTorch (CUDA eager) | 305.489 | — | 0.384 | — |
| PyTorch (CUDA torch.compile) | 16.467 | — | 102.335 | — |
| JAX (CUDA jit) | 21.630 | — | 4.595 | — |
| Numba (parallel) | — | 1,171.142 | — | 1.995 |
| PyTorch (shifted stencil) | — | 10,149.087 | — | 9.534 |
| JAX (jit shifted stencil) | — | 3,079.747 | — | 3.545 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 45.146 | 1,391.261 | 1.626 | 1.905 |
| Parakeet (online parfor, O(N) mem) | 1,172.964 | 1,437.910 | 1.457 | 1.661 |
| PyTorch (CUDA eager) | 47.134 | — | 0.259 | — |
| PyTorch (CUDA torch.compile) | 16.479 | — | 20.969 | — |
| JAX (CUDA jit) | 11.483 | — | 3.831 | — |
| SciPy (cdist + logsumexp) | — | 28,845.866 | — | 28.749 |
| Numba (parallel online) | — | 1,198.739 | — | 2.736 |
| PyTorch (cdist + logsumexp) | — | 1,602.217 | — | 1.640 |
| JAX (jit + logsumexp) | — | 462.476 | — | 0.588 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.329 | 707.640 | 0.250 | 0.877 |
| Parakeet (NumPy vectorized) | 9.564 | 715.990 | 0.455 | 1.066 |
| PyTorch (CUDA eager) | 859.522 | — | 0.860 | — |
| JAX (CUDA jit) | 34.444 | — | 0.167 | — |
| NumPy (vectorized RK4) | — | 97,907.205 | — | 113.920 |
| Numba (parallel) | — | 706.406 | — | 1.163 |
| PyTorch (vectorized RK4) | — | 7,296.316 | — | 7.205 |
| JAX (jit + fori_loop) | — | 7,156.314 | — | 7.160 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 948.196 | 256.467 | 1.157 | 0.511 |
| Parakeet (par.value_and_grad) | 73.957 | 1,041.226 | 0.786 | 1.344 |
| Parakeet (closed-form grad) | 72.315 | 1,064.411 | 0.780 | 1.329 |
| PyTorch (CUDA autograd) | 35.423 | — | 0.094 | — |
| JAX (CUDA jit + value_and_grad) | 30.540 | — | 0.382 | — |
| NumPy (vectorized GD) | — | 767.608 | — | 0.800 |
| Numba (parallel) | — | 286.063 | — | 1.358 |
| PyTorch (autograd GD) | — | 394.327 | — | 0.407 |
| JAX (jit + value_and_grad) | — | 2,489.728 | — | 2.567 |
| scikit-learn (L-BFGS solver) | — | 206.829 | — | 0.279 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.869 | 8.468 | 0.325 | 0.510 |
| JAX (sorted segment sum) | 6.527 | — | 0.163 | — |
| Parakeet (comprehension) | — | 7.305 | — | 0.250 |
| Parakeet (loop, 1T) | — | 8.324 | — | 0.265 |
| SciPy (scipy.sparse CSR) | — | 55.226 | — | 0.062 |
| Numba (parallel) | — | 20.150 | — | 0.924 |
| PyTorch (sparse CSR mm) | — | 9.847 | — | 0.029 |
| JAX (jit segment_sum) | — | 152.371 | — | 0.279 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.612 | 2.659 | 0.343 | 0.379 |
| JAX (batched anti-diagonals) | 3.656 | — | 0.122 | — |
| Parakeet (loop, 1T) | — | 51.980 | — | 0.234 |
| Numba (parallel) | — | 2.826 | — | 0.760 |
| NumPy (anti-diagonal batched) | — | 587.037 | — | 0.591 |
| PyTorch (anti-diagonal batched) | — | 113.530 | — | 0.116 |
| JAX (vmap + lax.scan) | — | 83.647 | — | 0.348 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.275 | 2.799 | 0.383 | 0.243 |
| JAX (jit + lax.scan) | 2.857 | 34.390 | 0.122 | 0.194 |
| NumPy (batched vectorized) | — | 412.149 | — | 0.436 |
| Numba (parallel) | — | 2.625 | — | 1.139 |
| PyTorch (batched vectorized) | — | 43.325 | — | 0.054 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.275 | 4.776 | 0.349 | 1.496 |
| Parakeet (par.map) | 0.256 | — | 0.269 | — |
| Parakeet (comprehension) | 0.240 | 5.426 | 0.240 | 0.161 |
| PyTorch (torch.compile) | 0.115 | — | 3.149 | — |
| PyTorch (eager) | 0.609 | — | 0.061 | — |
| JAX (jit) | 0.268 | — | 0.173 | — |
| Parakeet (par operators) | — | 5.204 | — | 0.167 |
| Parakeet (loop, 1T) | — | 5.807 | — | 0.164 |
| NumPy (broadcast) | — | 138.825 | — | 0.164 |
| Numba (parallel) | — | 2.691 | — | 0.732 |
| Numba (1T) | — | 59.736 | — | 0.230 |
| PyTorch (CPU) | — | 10.002 | — | 0.053 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.194 | — | 0.444 | — |
| Parakeet (comprehension) | 0.211 | 3.294 | 0.347 | 0.150 |
| JAX (jit) | 3.422 | — | 0.093 | — |
| Parakeet (par operators) | — | 3.320 | — | 0.161 |
| Parakeet (loop, 1T) | — | 66.879 | — | 0.201 |
| NumPy (vectorized) | — | 908.732 | — | 0.966 |
| Numba (parallel) | — | 5.510 | — | 0.388 |
| Numba (1T) | — | 58.876 | — | 0.191 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.775 | — | 0.455 | — |
| Parakeet (NumPy) | 1.971 | 6.668 | 1.757 | 0.379 |
| Parakeet (comprehension) | 7.132 | 5.348 | 1.878 | 0.188 |
| PyTorch (torch.compile) | 0.430 | — | 1.109 | — |
| JAX (jit) | 0.420 | — | 1.583 | — |
| Parakeet (par operators) | — | 3.059 | — | 0.158 |
| Parakeet (loop, 1T) | — | 35.576 | — | 0.212 |
| NumPy (broadcast) | — | 690.796 | — | 0.692 |
| Numba (parallel) | — | 2.299 | — | 0.333 |
| PyTorch (broadcast) | — | 55.434 | — | 0.054 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.830 | 11.970 | 0.506 | 0.299 |
| Parakeet (par.parfor) | 24.336 | — | 0.303 | — |
| Parakeet (comprehension) | 0.770 | 13.018 | 0.330 | 0.251 |
| PyTorch (torch.compile) | 0.242 | — | 3.275 | — |
| JAX (jit) | 1.694 | — | 0.063 | — |
| Parakeet (par operators) | — | 7.148 | — | 0.217 |
| Parakeet (loop, 1T) | — | 49.236 | — | 0.249 |
| NumPy (slicing) | — | 48.684 | — | 0.049 |
| Numba (parallel) | — | 8.000 | — | 0.327 |
| PyTorch (conv2d) | — | 48.379 | — | 0.059 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.232 | — | 0.255 | — |
| JAX (associative_scan) | 0.720 | — | 1.550 | — |
| Parakeet (parallel scan) | — | 3.608 | — | 0.156 |
| Parakeet (SciPy lfilter) | — | 2.900 | — | 0.159 |
| Parakeet (1T) | — | 25.052 | — | 0.153 |
| SciPy (lfilter) | — | 36.733 | — | 0.036 |
| Numba (1T) | — | 15.739 | — | 0.111 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.162 | 18.670 | 0.788 | 0.391 |
| Parakeet (comprehension) | 3.166 | 18.440 | 0.675 | 0.398 |
| PyTorch (torch.compile) | 0.440 | — | 1.776 | — |
| JAX (jit) | 0.722 | — | 0.567 | — |
| Parakeet (loop, 1T) | — | 269.536 | — | 0.544 |
| NumPy (matmul + add.at) | — | 104.681 | — | 0.108 |
| Numba (parallel) | — | 8.146 | — | 1.806 |
| PyTorch (cdist + scatter) | — | 6.790 | — | 0.026 |
| scikit-learn (KMeans, 1 iter) | — | 44.022 | — | 0.078 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.010 | — | 0.427 | — |
| Parakeet (Biotite sequences to score) | 26.982 | 4.529 | 0.554 | 0.639 |
| Parakeet (score-only, multicore) | — | 1.416 | — | 0.387 |
| Parakeet (traceback, multicore) | — | 1.538 | — | 0.627 |
| Parakeet (traceback, 1T) | — | 14.565 | — | 0.630 |
| Biopython (C PairwiseAligner) | — | 15.716 | — | 0.019 |
| Biotite (Cython align_optimal) | — | 24.526 | — | 0.026 |
| parasail (C SIMD) | — | 13.203 | — | 0.014 |
| Numba (parallel) | — | 1.501 | — | 1.454 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.628 | — | 0.527 | — |
| Parakeet (list[str] to result) | 45.261 | 2.211 | 0.502 | 0.289 |
| Parakeet (pandas Arrow strings to result) | 45.562 | 1.527 | 0.337 | 0.287 |
| Parakeet (Myers, multicore) | — | 1.080 | — | 0.654 |
| Parakeet (Myers, 1T) | — | 4.466 | — | 0.252 |
| Parakeet (naive DP, multicore) | — | 4.375 | — | 0.279 |
| edlib (C++ Myers) | — | 7.296 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.984 | — | 0.005 |
| Numba (parallel) | — | 0.811 | — | 2.977 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.941 | — | 1.440 | — |
| PyTorch (torch.compile float32) | 0.630 | — | 2.344 | — |
| Parakeet (tiled, multicore) | — | 41.531 | — | 4.023 |
| Parakeet (tiled, 1T) | — | 56.629 | — | 0.459 |
| Parakeet (naive loop, 1T) | — | 71.286 | — | 0.276 |
| RDKit (C++ BulkTanimoto) | — | 310.587 | — | 0.319 |
| Numba (parallel) | — | 3.553 | — | 0.876 |
| SciPy (cdist jaccard) | — | 7,911.195 | — | 8.377 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 0.894 | — | 3.731 | — |
| Parakeet (comprehension) | 1.306 | — | 3.784 | — |
| Parakeet (Biotite atoms to result) | 1.750 | — | 3.905 | — |
| PyTorch (batched SVD) | 1.481 | 8.125 | 0.707 | 0.051 |
| Parakeet (par.map, multicore) | — | 1.654 | — | 3.886 |
| Parakeet (comprehension, multicore) | — | 1.566 | — | 3.462 |
| Parakeet (naive loop, 1T) | — | 15.754 | — | 2.195 |
| NumPy (batched SVD) | — | 26.711 | — | 0.028 |
| Biotite (batched f32) | — | 26.356 | — | 0.032 |
| Parakeet (Biotite structures to result) | — | 2.742 | — | 3.321 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.391 | — | 0.270 | — |
| PyTorch (scatter_add) | 0.746 | — | 0.039 | — |
| Parakeet (scatter, multicore) | — | 18.770 | — | 0.352 |
| Parakeet (scatter, 1T) | — | 17.975 | — | 0.249 |
| Parakeet (naive loop, 1T) | — | 19.932 | — | 0.252 |
| NumPy (6× bincount) | — | 36.385 | — | 0.037 |
| Numba (1T) | — | 7.750 | — | 0.275 |
| Numba (parallel) | — | 73.196 | — | 3.473 |
| PyTorch (scatter) | — | 32.648 | — | 0.039 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.238 | 1.361 | 0.589 | 0.390 |
| Parakeet (par.parfor) | 0.230 | 1.395 | 0.361 | 0.335 |
| Parakeet (NumPy) | 0.404 | 8.118 | 2.000 | 2.089 |
| Parakeet (Biotite atoms to result) | 1.575 | — | 5.092 | — |
| PyTorch (torch.compile) | 0.072 | — | 1.476 | — |
| JAX (jit) | 0.205 | — | 0.381 | — |
| Parakeet (loop, 1T) | — | 10.560 | — | 0.321 |
| NumPy (broadcast) | — | 33.853 | — | 0.039 |
| Biotite (dihedral) | — | 45.051 | — | 0.046 |
| Numba (parallel) | — | 1.484 | — | 1.223 |
| PyTorch (vectorized) | — | 13.639 | — | 0.033 |
| Parakeet (Biotite backbone to result) | — | 9.537 | — | 5.838 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.192 | — | 0.406 | — |
| Parakeet (filter_pairs) | 1.660 | — | 0.330 | — |
| Parakeet (Biotite atoms to result) | 3.526 | 4.844 | 0.415 | 0.429 |
| PyTorch (cdist + nonzero) | 0.813 | — | 0.055 | — |
| Parakeet (cell list, multicore) | — | 1.724 | — | 1.019 |
| Parakeet (filtered comprehension) | — | 2.459 | — | 0.552 |
| Parakeet (par.filter_pairs) | — | 3.882 | — | 0.354 |
| Parakeet (loop, 1T) | — | 16.327 | — | 0.332 |
| SciPy (cKDTree.query_pairs) | — | 6.068 | — | 0.008 |
| Biotite (CellList) | — | 10.887 | — | 0.019 |
| Numba (parallel O(N^2)) | — | 5.266 | — | 1.939 |
| SciPy (cdist full matrix) | — | 132.311 | — | 0.152 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 115.242 | 207.652 | 0.653 | 0.753 |
| Parakeet (FASTQ text pairs to result) | 163.847 | 225.954 | 0.675 | 0.670 |
| Parakeet (read comprehension) | — | 220.811 | — | 0.855 |
| Parakeet (rolling loop, 1T) | — | 709.809 | — | 1.188 |
| Numba (parallel rolling) | — | 595.305 | — | 4.740 |
| Biotite (KmerAlphabet) | — | 7,916.918 | — | 12.318 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 4.891 | — | 0.786 | — |
| Parakeet (list[str] to result) | 6.331 | 5.160 | 0.243 | 0.208 |
| Parakeet (packed, multicore) | — | 1.650 | — | 0.964 |
| Parakeet (packed, 1T) | — | 9.919 | — | 0.545 |
| Numba (same unitig scoring, parallel) | — | 1.853 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 5.495 | — | 0.809 | — |
| Parakeet (list[str] to abundance) | 38.630 | 62.522 | 0.843 | 0.918 |
| Parakeet (rolling EC + EM, multicore) | — | 10.445 | — | 0.814 |
| Parakeet (k-mer + EM, multicore) | — | 143.632 | — | 0.750 |
| Parakeet (rolling EC + EM, 1T) | — | 84.079 | — | 0.771 |
| salmon quant (C++ CLI, multithreaded) | — | 802.909 | — | 1.062 |
| Numba (parallel EC + EM) | — | 69.895 | — | 5.365 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.982 | 1.837 |
| Parakeet (1T) | 25.765 | 0.028 |
| Numba (parallel, 32T) | 10.872 | 13.835 |
| isovar (openvax Python) | 15,978.578 | 16.061 |
| Python (pure reference) | 2,481.418 | 2.467 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.802 | 0.443 |
| Parakeet (pandas, dense keys) | 3.457 | 0.639 |
| Parakeet (SeriesGroupBy .agg) | 3.812 | 0.449 |
| Parakeet (pandas, dynamic keys) | 22.719 | 0.597 |
| Parakeet (direct pd.DataFrame) | 24.667 | 0.026 |
| pandas (eager) | 16.661 | 0.024 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 25.980 | 0.516 |
| Parakeet (direct pd.DataFrame) | 28.285 | 0.030 |
| pandas (eager) | 12.112 | 0.016 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.436 | 0.630 |
| Parakeet (direct pd.DataFrame) | 15.667 | 0.016 |
| pandas (eager) | 7.052 | 0.010 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.415 | 0.237 |
| Parakeet (direct pd.DataFrame) | 6.578 | 0.007 |
| pandas (eager) | 4.315 | 0.005 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.187 | 0.353 |
| Parakeet (direct pd.Series) | 3.535 | 0.004 |
| pandas (eager) | 18.321 | 0.029 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.208 | 0.358 |
| Parakeet (direct pd.Series) | 6.279 | 0.012 |
| pandas (eager) | 20.336 | 0.021 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.849 | 0.331 |
| pandas (eager, object str) | 13.992 | 0.018 |
| Parakeet (direct pd.Series Arrow) | 2.085 | 0.002 |
| pandas (eager, pyarrow str) | 14.468 | 0.017 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 8.885 | 0.414 |
| Parakeet (direct pd.Series Float64) | 9.278 | 0.009 |
| pandas (eager) | 20.140 | 0.021 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 5.046 | 0.275 |
| Parakeet (direct pd.DataFrame) | 8.176 | 0.009 |
| pandas (eager) | 18.742 | 0.023 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.503 | 0.157 |
| Python class + NumPy (eager) | 5.131 | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 3.640 | 0.128 |
| Parakeet (Alphabet LUT) | 1.271 | 0.128 |
| Parakeet (loop, 1T) | 1.786 | 0.097 |
| NumPy (broadcast) | 11.690 | 0.013 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.540 | 0.709 |
| Parakeet (comprehension) | 0.612 | 0.443 |
| Parakeet (par.* combinators) | 0.654 | 0.456 |
| Parakeet (par.map) | 0.690 | 0.458 |
| Parakeet (for loop) | 0.627 | 0.433 |
| Numba (parallel) | 0.375 | 1.280 |
| Faiss (IndexFlatL2) | 0.074 | 0.004 |
| SciPy (cKDTree) | 10.218 | 0.016 |
| scikit-learn (brute) | 1.272 | 0.024 |
| PyKeOps | 0.099 | 5.611 |
| PyTorch (cdist) | 0.444 | 0.020 |
| NumPy | 16.738 | 0.016 |
| JAX jit (blocked GEMM) | 0.575 | 0.261 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.390 | 0.498 |
| Parakeet (par.nn helpers) | 1.380 | 0.349 |
| Parakeet (comprehension) | 1.032 | 0.315 |
| Parakeet (par.* combinators) | 1.343 | 0.356 |
| Parakeet (for loop) | 3.548 | 0.352 |
| Numba (parallel) | 0.749 | 2.091 |
| PyKeOps | 0.189 | 4.954 |
| SciPy (cdist) | 1.440 | 0.007 |
| PyTorch (cdist) | 0.832 | 0.008 |
| NumPy | 17.618 | 0.018 |
| JAX jit (blocked GEMM) | 2.262 | 0.105 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.514 | 0.002 |
| Parakeet (comprehension) | 1.564 | 0.002 |
| Parakeet (par.* combinators) | 1.473 | 0.001 |
| Parakeet (par.map) | 1.569 | 0.001 |
| Parakeet (for loop) | 1.466 | 0.002 |
| Numba (parallel) | 4.201 | 0.004 |
| Faiss (IndexFlatL2) | 0.911 | 0.004 |
| SciPy (cKDTree) | 13.271 | 0.022 |
| scikit-learn (brute) | 18.092 | 0.019 |
| PyKeOps | 2.240 | 0.006 |
| PyTorch (cdist) | 2.143 | 0.017 |
| NumPy | 316.101 | 0.334 |
| JAX jit (blocked GEMM) | 5.362 | 0.089 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.447 | 0.005 |
| Parakeet (par.nn helpers) | 4.374 | 0.004 |
| Parakeet (comprehension) | 3.219 | 0.003 |
| Parakeet (par.* combinators) | 4.362 | 0.004 |
| Parakeet (for loop) | 21.486 | 0.017 |
| Numba (parallel) | 5.306 | 0.006 |
| PyKeOps | 4.317 | 0.007 |
| SciPy (cdist) | 86.807 | 0.087 |
| PyTorch (cdist) | 24.049 | 0.096 |
| NumPy | 356.385 | 0.356 |
| JAX jit (blocked GEMM) | 11.602 | 0.134 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.861 | 0.340 |
| Parakeet (par.nn helpers) | 2.019 | 0.308 |
| Parakeet (par.* combinators) | 10.565 | 1.006 |
| PyTorch SDPA | 0.395 | 0.005 |
| NumPy | 6.481 | 0.011 |
| JAX jit (causal SDPA) | 3.468 | 0.115 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.076 | 0.299 |
| Parakeet (par.nn helpers) | 2.072 | 0.303 |
| Parakeet (par.* combinators) | 38.550 | 0.294 |
| PyTorch (cross_entropy) | 0.439 | 0.005 |
| NumPy | 4.168 | 0.018 |
| JAX jit (blocked logsumexp) | 4.425 | 0.175 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.978 | 0.295 |
| Parakeet (comprehension) | 0.706 | 0.293 |
| Parakeet (NumPy broadcast) | 0.659 | 0.289 |
| Parakeet (for loop) | 0.674 | 0.287 |
| Numba (parallel) | 0.734 | 2.971 |
| Numba (serial) | 0.261 | 0.379 |
| PyTorch (scatter_add) | 0.459 | 0.001 |
| NumPy | 0.704 | 0.001 |
| JAX jit (segment sum) | 0.884 | 0.084 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.29.2 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`b12e726578a6`](https://github.com/iskandr/parakeet/commit/b12e726578a6d6ffe166c5fc29ad0a4c92cf8b5c).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-T0nmhxl6HdAO1xuszbCTFf) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-lK63mWmlRq4KtZd5Ju3Gfl) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-6ry4TzfxSnzKKEFWN7qbuL) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-gQZHfX5BiKgJG4pc8GVHKB) · [local_containers](https://modal.com/apps/iskandr/main/ap-EtMe3nSlWdW1kehjL5YSlv) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-1G0jttCM9sdYjzvwXWiTcK) · [index_networks](https://modal.com/apps/iskandr/main/ap-7YI5BnZFSeoxQSAy3K6LPi) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-qBEWirIO4chaViGiEPt16T) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-LkrJrgmor36vf48O46LQp3) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-PlglBElUT7xHUmzzhgX8aI) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-rSeoMmPyA8pnUFBWz8NupR) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-nH2x7EolsvO6o0crZwfMPV) · [torch_interop](https://modal.com/apps/iskandr/main/ap-TSTESP2qruihBVd0sr3hjH) · [nanogpt](https://modal.com/apps/iskandr/main/ap-qaUN7j7NoqUAx5uoqb0GX8) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-FFbp9dg7JYnzkV5d34UxSb)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-M0efxje3ZX6IpQqYJhIj0O) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-8MORImY0fwaE4yVpWd3aFI) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-WcD2LqYIr3Kcvz2FoRQe2b) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-247iyIl2fhfn9odiURbACR) · [local_containers](https://modal.com/apps/iskandr/main/ap-C6ndJZ6Xoo7kBNRqtzNYpE) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-1BMxl6TPSnfFGWwuzM9OsL) · [index_networks](https://modal.com/apps/iskandr/main/ap-DEd7L4ln4lEkVviw0CUUym) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-vXZCiGqEHZgaKKloXUF4PG) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-FqFALzSYkEdWlBYplzOesc) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-4sAtQ6RsRMWZLmDdsQOsfR) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-MHgAz3ojsNoo5jOGGfSKS6) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-EsbugQjwXDJ8Ox1Its1933) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-UB5FPo0np5PGPls4oZ1isT) · [torch_interop](https://modal.com/apps/iskandr/main/ap-i8rbACUAM7f52qBEaH6vGu) · [nanogpt](https://modal.com/apps/iskandr/main/ap-qQH6hzUI3f8WTTmGxyzzON) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-dzSERgsXVW3Uf1WITdii2k)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.2/benchmarks)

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
| Parakeet (planned) | 0.216 | 0.613 | 0.796 | 0.501 |
| Parakeet (source order) | 213.905 | 20.115 | 1.141 | 0.217 |
| JAX jit (factored) | 0.326 | 0.662 | 0.251 | 0.195 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.218 | 0.584 | 0.516 | 0.208 |
| Parakeet (source order) | 0.738 | 0.484 | 0.429 | 0.185 |
| JAX jit (factored) | 0.255 | 0.176 | 0.192 | 0.079 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.161 | 0.532 | 0.534 | 0.239 |
| Parakeet (source order) | 0.862 | 0.977 | 0.467 | 0.209 |
| JAX jit (factored) | 0.281 | 0.481 | 0.139 | 0.067 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.292 | 1.245 | 0.710 | 0.191 |
| Parakeet (separate projections) | 0.335 | 1.092 | 0.657 | 0.009 |
| JAX jit (factored) | 0.385 | 3.498 | 3.795 | 0.068 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.359 | 3.464 | 0.692 | 0.627 |
| JAX jit (sorted segment reductions) | 0.502 | 5.969 | 0.341 | 0.500 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.584 | 1.545 | 0.410 | 0.521 |
| JAX jit (rolling hyperplanes) | 2.770 | 4.744 | 0.178 | 0.397 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.851 | 1.236 | 0.395 | 0.547 |
| Parakeet (Arrow input) | 3.879 | 5.301 | 0.267 | 0.228 |
| pandas Categorical | — | 0.047 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.212 | 1.246 | 0.226 | 0.180 |
| JAX jit (static dictionary) | 0.263 | 0.370 | 0.102 | 0.096 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.279 | 1.468 | 0.337 | 0.510 |
| JAX jit (packed gather) | 0.222 | 2.700 | 0.118 | 0.176 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.496 | 15.415 | 0.003 | 0.621 |
| PyTorch eager | 0.336 | 1.060 | 0.002 | 0.004 |
| torch.compile | 0.314 | 0.504 | 1.038 | 2.491 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 7.213 | 2.917 | 1.364 | 0.569 |
| PyTorch eager | 0.051 | 0.303 | 0.113 | 0.031 |
| torch.compile | 0.085 | 0.241 | 3.841 | 18.406 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.454 | 2.398 | 1.794 | 0.837 |
| xarray with CuPy | 0.394 | — | 0.292 | — |
| xarray with NumPy | — | 4.130 | — | 0.007 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.917 | 2.823 | 0.531 | 1.149 |
| xarray with CuPy | 0.648 | — | 0.108 | — |
| xarray with NumPy | — | 9.359 | — | 0.017 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.308 | 2.637 | 0.406 | 0.375 |
| CuPy sparse | 0.420 | — | 7.519 | — |
| SciPy sparse | — | 7.598 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.490 | 2.155 | 0.414 | 0.376 |
| CuPy | 1.094 | — | 4.937 | — |
| Parakeet (Arrow batch to result) | 1.741 | 2.938 | 0.003 | 0.003 |
| NumPy | — | 0.530 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 4.566 | 17.241 | 2.126 | 0.938 |
| CuPy | 0.745 | — | 5.408 | — |
| NumPy | — | 3.753 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.876 | 1.151 | 1.523 | 1.010 |
| CuPy | 0.953 | — | 6.619 | — |
| NumPy | — | 7.274 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.469 | 2.212 | 0.976 | 0.642 |
| CuPy | 0.547 | — | 1.155 | — |
| NumPy | — | 0.758 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 1.064 | 1.680 | 0.463 |
| CuPy | 0.329 | — | 0.300 | — |
| NumPy | — | 0.497 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.521 | 1.679 | 0.890 | 0.727 |
| CuPy | 0.912 | — | 0.100 | — |
| NumPy | — | 1.419 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.328 | 0.859 | 0.361 | 0.277 |
| CuPy | 0.135 | — | 0.418 | — |
| NumPy | — | 0.395 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.366 | 0.142 | 0.250 | 0.197 |
| RDKit bulk (CPU) | 0.027 | 0.034 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.604 | 10.858 | 0.010 | 0.010 |
| RDKit parse and bulk (CPU) | 5.650 | 5.886 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.2/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.680 | 0.316 | 0.506 |
| CuPy | 0.327 | — | 4.816 | — |
| NumPy | — | 7.422 | — | 0.011 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.222 | 0.388 | 0.206 | 0.198 |
| CuPy | 0.190 | — | 0.166 | — |
| NumPy | — | 0.985 | — | 0.001 |

<!-- end measurements -->
