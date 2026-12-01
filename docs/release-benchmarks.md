# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.3 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.3) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.613 | 399.894 | 0.642 | 1.089 |
| Parakeet (comprehension) | 29.547 | 422.950 | 0.557 | 0.789 |
| Parakeet (par.* combinators) | 31.516 | 437.596 | 0.544 | 0.831 |
| Parakeet (par.map) | 29.538 | 413.782 | 0.225 | 0.914 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.292 | — | 0.197 | — |
| torch.compile | 17.286 | — | 4.781 | — |
| torch.compile (broadcast) | 73.453 | — | 6.667 | — |
| JAX jit | 129.995 | — | 0.330 | — |
| JAX jit (blocked GEMM) | 24.455 | 666.585 | 1.680 | 1.145 |
| Faiss (IndexFlatL2) | 16.122 | 607.762 | 0.092 | 0.673 |
| PyKeOps | 42.556 | 1,212.768 | 0.155 | 6.502 |
| Numba (parallel) | — | 1,554.549 | — | 2.789 |
| SciPy (cKDTree) | — | 8,932.770 | — | 7.966 |
| scikit-learn (brute) | — | 9,731.359 | — | 9.758 |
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
| Parakeet (NumPy style) · untiled | 6.392 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.136 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.412 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.148 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.198 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.196 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.210 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.211 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.373 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.437 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.388 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.442 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.125 | 1,796.350 | 1.859 | 2.228 |
| Parakeet (par.nn helpers) | 68.078 | 1,781.216 | 0.324 | 2.097 |
| Parakeet (comprehension) | 68.086 | 1,677.583 | 1.001 | 1.899 |
| Parakeet (par.* combinators) | 68.108 | 1,814.642 | 0.318 | 2.154 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.659 | — | 0.089 | — |
| torch.compile | 34.345 | — | 3.473 | — |
| torch.compile (broadcast) | 90.837 | — | 2.799 | — |
| JAX jit | 148.341 | — | 7.938 | — |
| JAX jit (blocked GEMM) | 49.446 | 4,732.135 | 1.495 | 6.171 |
| PyKeOps | 46.372 | 2,226.994 | 0.133 | 7.033 |
| Numba (parallel) | — | 2,258.261 | — | 3.911 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.498 | 2,709.095 | 2.196 | 3.008 |
| Parakeet (par.nn helpers) | 27.629 | 2,718.243 | 0.332 | 3.044 |
| Parakeet (par.* combinators) | 46.250 | 5,405.714 | 2.796 | 6.618 |
| CuPy | 122.992 | — | 4.265 | — |
| PyTorch SDPA | 12.447 | 181.386 | 0.052 | 0.198 |
| torch.compile | 12.467 | — | 0.098 | — |
| JAX jit | 22.249 | — | 3.360 | — |
| JAX jit (causal SDPA) | 22.238 | 1,902.847 | 0.482 | 2.025 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.684 | 9.524 | 0.396 | 0.294 |
| Parakeet (comprehension) | 13.485 | 12.757 | 0.354 | 0.275 |
| Parakeet (NumPy broadcast) | 13.459 | 11.995 | 0.265 | 0.273 |
| Parakeet (for loop) | 13.462 | 13.237 | 0.292 | 0.272 |
| CuPy | 26.390 | — | 0.757 | — |
| PyTorch (scatter_add) | 26.377 | 61.448 | 0.062 | 0.063 |
| torch.compile | 13.228 | — | 0.774 | — |
| JAX jit | 13.013 | — | 0.143 | — |
| JAX jit (segment sum) | 16.542 | 58.258 | 0.124 | 0.151 |
| Numba (parallel) | — | 12.643 | — | 2.075 |
| Numba (serial) | — | 39.872 | — | 0.633 |
| NumPy | — | 108.557 | — | 0.108 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 20.446 | 0.931 |
| Parakeet (pure BFS, multicore) | 12.635 | 0.983 |
| Parakeet (BFS->DFS, 1T) | 20.673 | 1.143 |
| Parakeet (BFS->DFS, multicore) | 13.947 | 1.189 |
| scikit-learn (HistGB) | 67.285 | 0.096 |
| LightGBM (1 tree) | 5.089 | 0.038 |
| XGBoost (hist, 1 tree) | 3.600 | 0.018 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.348 | 0.010 |
| Parakeet (pure BFS, multicore) | 5.835 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 9.287 | 0.010 |
| Parakeet (BFS->DFS, multicore) | 6.332 | 0.007 |
| scikit-learn (HistGB) | 61.986 | 0.067 |
| LightGBM (1 tree) | 7.063 | 0.024 |
| XGBoost (hist, 1 tree) | 3.457 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.582 | 9,343.249 | 1.274 | 9.654 |
| Parakeet (par.nn helpers) | 37.516 | 8,932.284 | 0.244 | 9.385 |
| Parakeet (par.* combinators) | 86.427 | 143,338.755 | 1.333 | 144.106 |
| CuPy | 74.879 | — | 0.539 | — |
| PyTorch (cross_entropy) | 21.463 | 725.420 | 0.022 | 0.766 |
| torch.compile | 11.630 | — | 1.497 | — |
| JAX jit | 14.303 | — | 4.700 | — |
| JAX jit (blocked logsumexp) | 21.373 | 1,674.169 | 1.158 | 1.759 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 0.984 | 1.744 | 0.009 / 0.297 | 96 → 87 | 6.87e-05 |
| Medium | 4.224 | 5.176 | 0.008 / 0.331 | 178 → 149 | 6.55e-05 |
| Large | 16.849 | 19.103 | 2.721 / 0.684 | 307 → 193 | 5.58e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.583 | 31.990 | 0.570 | 0.158 | 0 | 0 | — |
| Parakeet functional FP32 | 4.810 | 39.314 | 11.585 | 10.993 | 9e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.026 | — | 16.935 | — | 7.7e-05 | — | 90 |
| Parakeet packed TF32 | 8.520 | — | 6.425 | — | 7e-05 | — | 124 |
| Parakeet resident TF32 | 1.071 | — | 10.983 | — | 7.3e-05 | — | 89 |
| Parakeet tuned TF32 | 0.984 | — | 8.036 | — | 7.5e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.320 | — | 16.842 | — | 7.7e-05 | — | 106 |
| torch.compile FP32 | 2.471 | 17.324 | 11.619 | 27.708 | 6e-08 | 1e-07 | — |
| torch.compile TF32 | 2.478 | — | 3.835 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.464 | — | 7.547 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.072 | 31.754 | 33.315 | 1.719 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.985 | — | 11.102 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.234 | 30.083 | 8.156 | 0.793 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.744 | — | 4.630 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 46.363 | — | 11.988 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 12.700 | 189.541 | 0.025 | 0.552 | 0 | 0 | — |
| Parakeet functional FP32 | 25.128 | 305.928 | 19.294 | 26.459 | 2.3e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.726 | — | 16.533 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.702 | — | 11.567 | — | 7.8e-05 | — | 218 |
| Parakeet resident TF32 | 5.716 | — | 27.114 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.224 | — | 17.631 | — | 7.8e-05 | — | 149 |
| Parakeet nn.Module TF32 | 9.215 | — | 20.019 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 8.272 | 147.650 | 8.203 | 13.514 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.907 | — | 6.362 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.110 | — | 7.398 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.020 | 273.991 | 42.280 | 1.331 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.452 | — | 14.972 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.921 | 253.374 | 12.646 | 1.235 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.176 | — | 6.267 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 325.437 | — | 27.277 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.177 | 966.506 | 0.066 | 1.907 | 0 | 0 | — |
| Parakeet functional FP32 | 104.086 | 1,648.382 | 41.928 | 53.165 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 25.200 | — | 33.971 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.240 | — | 18.612 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.922 | — | 52.460 | — | 7.7e-05 (4 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 16.849 | — | 34.755 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 29.296 | — | 46.404 | — | 8.1e-05 (5 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.690 | 648.390 | 13.202 | 17.858 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.270 | — | 9.822 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.823 | — | 8.674 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.117 | 1,236.410 | 50.692 | 2.766 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.542 | — | 17.982 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.439 | 1,268.083 | 15.232 | 2.568 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 19.103 | — | 8.220 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,570.016 | — | 56.425 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.3/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.174 | 0.636 |
| Parakeet TF32 PTX | 8.425 | 32.627 |
| Parakeet TF32 NVRTC | 7.557 | 29.596 |
| Parakeet TF32 nvcc | 7.626 | 30.161 |
| torch.compile FP32 | 9.276 | 14.215 |
| torch.compile TF32 | 5.276 | 8.278 |
| torch.compile SDPA TF32 | 5.243 | 8.443 |
| JAX jit FP32 | 11.736 | 50.424 |
| JAX jit TF32 | 6.951 | 16.987 |
| JAX tuned (QKV + SDPA) FP32 | 10.781 | 15.296 |
| JAX tuned (QKV + SDPA) TF32 | 5.798 | 6.783 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 30.377 | 1,222.866 | 0.632 | 2.836 |
| Parakeet (2D comprehension) | 25.849 | 1,032.881 | 0.439 | 1.208 |
| PyTorch (CUDA eager) | 301.937 | — | 0.427 | — |
| PyTorch (CUDA torch.compile) | 16.332 | — | 149.744 | — |
| JAX (CUDA jit) | 27.481 | — | 7.310 | — |
| Numba (parallel) | — | 975.629 | — | 1.801 |
| PyTorch (shifted stencil) | — | 16,631.635 | — | 16.067 |
| JAX (jit shifted stencil) | — | 1,996.239 | — | 2.981 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 60.252 | 745.546 | 2.671 | 1.200 |
| Parakeet (online parfor, O(N) mem) | 1,172.141 | 1,148.593 | 1.601 | 1.405 |
| PyTorch (CUDA eager) | 46.549 | — | 0.375 | — |
| PyTorch (CUDA torch.compile) | 16.232 | — | 36.490 | — |
| JAX (CUDA jit) | 12.299 | — | 5.776 | — |
| SciPy (cdist + logsumexp) | — | 21,671.108 | — | 22.071 |
| Numba (parallel online) | — | 1,160.564 | — | 3.080 |
| PyTorch (cdist + logsumexp) | — | 2,885.892 | — | 3.049 |
| JAX (jit + logsumexp) | — | 1,152.676 | — | 1.298 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.978 | 607.490 | 0.369 | 0.798 |
| Parakeet (NumPy vectorized) | 9.712 | 603.734 | 0.656 | 1.014 |
| PyTorch (CUDA eager) | 872.966 | — | 0.873 | — |
| JAX (CUDA jit) | 34.913 | — | 0.258 | — |
| NumPy (vectorized RK4) | — | 49,572.520 | — | 44.166 |
| Numba (parallel) | — | 580.139 | — | 1.108 |
| PyTorch (vectorized RK4) | — | 8,618.150 | — | 8.655 |
| JAX (jit + fori_loop) | — | 4,961.133 | — | 5.025 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,268.296 | 776.403 | 1.835 | 1.128 |
| Parakeet (par.value_and_grad) | 76.772 | 2,459.261 | 1.039 | 2.806 |
| Parakeet (closed-form grad) | 75.496 | 2,407.434 | 1.030 | 2.746 |
| PyTorch (CUDA autograd) | 41.227 | — | 0.205 | — |
| JAX (CUDA jit + value_and_grad) | 31.353 | — | 0.549 | — |
| NumPy (vectorized GD) | — | 2,585.065 | — | 2.576 |
| Numba (parallel) | — | 903.723 | — | 2.096 |
| PyTorch (autograd GD) | — | 6,049.660 | — | 6.363 |
| JAX (jit + value_and_grad) | — | 3,837.274 | — | 4.373 |
| scikit-learn (L-BFGS solver) | — | 580.271 | — | 0.614 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.515 | 27.016 | 0.442 | 0.665 |
| JAX (sorted segment sum) | 6.675 | — | 0.213 | — |
| Parakeet (comprehension) | — | 24.168 | — | 0.311 |
| Parakeet (loop, 1T) | — | 25.959 | — | 0.329 |
| SciPy (scipy.sparse CSR) | — | 86.130 | — | 0.101 |
| Numba (parallel) | — | 37.775 | — | 1.082 |
| PyTorch (sparse CSR mm) | — | 32.156 | — | 0.056 |
| JAX (jit segment_sum) | — | 177.319 | — | 0.396 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.702 | 1.966 | 0.450 | 0.445 |
| JAX (batched anti-diagonals) | 5.246 | — | 0.173 | — |
| Parakeet (loop, 1T) | — | 26.979 | — | 0.235 |
| Numba (parallel) | — | 2.076 | — | 0.965 |
| NumPy (anti-diagonal batched) | — | 994.888 | — | 1.018 |
| PyTorch (anti-diagonal batched) | — | 170.905 | — | 0.210 |
| JAX (vmap + lax.scan) | — | 53.074 | — | 0.362 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.673 | 2.752 | 0.514 | 0.270 |
| JAX (jit + lax.scan) | 3.294 | 35.268 | 0.169 | 0.236 |
| NumPy (batched vectorized) | — | 384.541 | — | 0.372 |
| Numba (parallel) | — | 3.017 | — | 1.542 |
| PyTorch (batched vectorized) | — | 71.935 | — | 0.090 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.912 | 9.932 | 0.490 | 1.913 |
| Parakeet (par.map) | 0.939 | — | 0.371 | — |
| Parakeet (comprehension) | 0.925 | 6.457 | 0.346 | 0.255 |
| PyTorch (torch.compile) | 0.156 | — | 4.759 | — |
| PyTorch (eager) | 0.669 | — | 0.083 | — |
| JAX (jit) | 0.340 | — | 0.216 | — |
| Parakeet (par operators) | — | 7.667 | — | 0.241 |
| Parakeet (loop, 1T) | — | 10.413 | — | 0.273 |
| NumPy (broadcast) | — | 234.892 | — | 0.331 |
| Numba (parallel) | — | 5.036 | — | 1.022 |
| Numba (1T) | — | 98.184 | — | 0.369 |
| PyTorch (CPU) | — | 12.525 | — | 0.046 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.282 | — | 0.344 | — |
| Parakeet (comprehension) | 0.281 | 4.453 | 0.367 | 0.215 |
| JAX (jit) | 4.294 | — | 0.118 | — |
| Parakeet (par operators) | — | 4.456 | — | 0.228 |
| Parakeet (loop, 1T) | — | 109.108 | — | 0.296 |
| NumPy (vectorized) | — | 2,403.645 | — | 2.138 |
| Numba (parallel) | — | 8.830 | — | 0.597 |
| Numba (1T) | — | 105.339 | — | 0.318 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.240 | — | 0.332 | — |
| Parakeet (NumPy) | 2.469 | 6.628 | 2.545 | 0.576 |
| Parakeet (comprehension) | 9.422 | 5.479 | 2.577 | 0.273 |
| PyTorch (torch.compile) | 0.435 | — | 1.589 | — |
| JAX (jit) | 0.569 | — | 2.222 | — |
| Parakeet (par operators) | — | 2.719 | — | 0.223 |
| Parakeet (loop, 1T) | — | 67.854 | — | 0.317 |
| NumPy (broadcast) | — | 1,023.130 | — | 1.038 |
| Numba (parallel) | — | 3.300 | — | 0.527 |
| PyTorch (broadcast) | — | 59.791 | — | 0.057 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.057 | 9.000 | 0.712 | 0.420 |
| Parakeet (par.parfor) | 24.999 | — | 0.425 | — |
| Parakeet (comprehension) | 0.905 | 11.024 | 0.458 | 0.348 |
| PyTorch (torch.compile) | 0.343 | — | 6.233 | — |
| JAX (jit) | 2.155 | — | 0.088 | — |
| Parakeet (par operators) | — | 6.368 | — | 0.303 |
| Parakeet (loop, 1T) | — | 77.252 | — | 0.364 |
| NumPy (slicing) | — | 54.295 | — | 0.056 |
| Numba (parallel) | — | 8.623 | — | 0.533 |
| PyTorch (conv2d) | — | 230.915 | — | 0.243 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.983 | — | 0.372 | — |
| JAX (associative_scan) | 0.930 | — | 2.193 | — |
| Parakeet (parallel scan) | — | 4.993 | — | 0.228 |
| Parakeet (SciPy lfilter) | — | 5.179 | — | 0.239 |
| Parakeet (1T) | — | 45.704 | — | 0.231 |
| SciPy (lfilter) | — | 108.007 | — | 0.108 |
| Numba (1T) | — | 33.355 | — | 0.168 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.297 | 12.733 | 1.077 | 0.556 |
| Parakeet (comprehension) | 4.248 | 12.636 | 0.926 | 0.563 |
| PyTorch (torch.compile) | 0.597 | — | 2.494 | — |
| JAX (jit) | 1.079 | — | 0.586 | — |
| Parakeet (loop, 1T) | — | 415.270 | — | 0.824 |
| NumPy (matmul + add.at) | — | 196.604 | — | 0.203 |
| Numba (parallel) | — | 16.837 | — | 2.862 |
| PyTorch (cdist + scatter) | — | 16.682 | — | 0.024 |
| scikit-learn (KMeans, 1 iter) | — | 71.881 | — | 0.120 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.3/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.187 | — | 0.625 | — |
| Parakeet (Biotite sequences to score) | 27.788 | 5.064 | 0.862 | 0.660 |
| Parakeet (score-only, multicore) | — | 1.289 | — | 0.403 |
| Parakeet (traceback, multicore) | — | 1.642 | — | 0.656 |
| Parakeet (traceback, 1T) | — | 15.956 | — | 0.613 |
| Biopython (C PairwiseAligner) | — | 16.273 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 26.741 | — | 0.027 |
| parasail (C SIMD) | — | 14.667 | — | 0.014 |
| Numba (parallel) | — | 1.594 | — | 1.490 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.903 | — | 0.783 | — |
| Parakeet (list[str] to result) | 45.733 | 2.318 | 0.729 | 0.316 |
| Parakeet (pandas Arrow strings to result) | 45.325 | 1.691 | 0.475 | 0.318 |
| Parakeet (Myers, multicore) | — | 0.935 | — | 0.659 |
| Parakeet (Myers, 1T) | — | 4.682 | — | 0.242 |
| Parakeet (naive DP, multicore) | — | 4.873 | — | 0.289 |
| edlib (C++ Myers) | — | 7.965 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.271 | — | 0.005 |
| Numba (parallel) | — | 0.777 | — | 2.737 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.759 | — | 2.040 | — |
| PyTorch (torch.compile float32) | 0.804 | — | 4.804 | — |
| Parakeet (tiled, multicore) | — | 38.611 | — | 4.157 |
| Parakeet (tiled, 1T) | — | 62.513 | — | 0.499 |
| Parakeet (naive loop, 1T) | — | 76.486 | — | 0.299 |
| RDKit (C++ BulkTanimoto) | — | 353.663 | — | 0.368 |
| Numba (parallel) | — | 3.707 | — | 0.943 |
| SciPy (cdist jaccard) | — | 8,082.990 | — | 8.042 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.256 | — | 5.777 | — |
| Parakeet (comprehension) | 1.333 | — | 5.855 | — |
| Parakeet (Biotite atoms to result) | 3.117 | — | 6.045 | — |
| PyTorch (batched SVD) | 2.131 | 8.140 | 1.116 | 0.057 |
| Parakeet (par.map, multicore) | — | 1.596 | — | 3.834 |
| Parakeet (comprehension, multicore) | — | 1.659 | — | 3.752 |
| Parakeet (naive loop, 1T) | — | 17.916 | — | 2.400 |
| NumPy (batched SVD) | — | 27.774 | — | 0.029 |
| Biotite (batched f32) | — | 27.291 | — | 0.029 |
| Parakeet (Biotite structures to result) | — | 3.130 | — | 3.450 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.594 | — | 0.398 | — |
| PyTorch (scatter_add) | 0.961 | — | 0.038 | — |
| Parakeet (scatter, multicore) | — | 18.954 | — | 0.373 |
| Parakeet (scatter, 1T) | — | 22.126 | — | 0.277 |
| Parakeet (naive loop, 1T) | — | 21.298 | — | 0.266 |
| NumPy (6× bincount) | — | 41.258 | — | 0.042 |
| Numba (1T) | — | 8.521 | — | 0.304 |
| Numba (parallel) | — | 99.339 | — | 3.802 |
| PyTorch (scatter) | — | 35.434 | — | 0.031 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.430 | 1.503 | 0.858 | 0.445 |
| Parakeet (par.parfor) | 0.390 | 1.412 | 0.526 | 0.344 |
| Parakeet (NumPy) | 0.577 | 7.720 | 3.029 | 2.149 |
| Parakeet (Biotite atoms to result) | 3.103 | — | 8.276 | — |
| PyTorch (torch.compile) | 0.129 | — | 2.398 | — |
| JAX (jit) | 0.349 | — | 0.492 | — |
| Parakeet (loop, 1T) | — | 11.304 | — | 0.344 |
| NumPy (broadcast) | — | 36.141 | — | 0.042 |
| Biotite (dihedral) | — | 46.919 | — | 0.053 |
| Numba (parallel) | — | 1.467 | — | 1.298 |
| PyTorch (vectorized) | — | 13.240 | — | 0.025 |
| Parakeet (Biotite backbone to result) | — | 8.100 | — | 6.066 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.819 | — | 0.591 | — |
| Parakeet (filter_pairs) | 2.140 | — | 0.489 | — |
| Parakeet (Biotite atoms to result) | 4.938 | 4.563 | 0.599 | 0.395 |
| PyTorch (cdist + nonzero) | 0.960 | — | 0.057 | — |
| Parakeet (cell list, multicore) | — | 1.812 | — | 0.906 |
| Parakeet (filtered comprehension) | — | 2.150 | — | 0.337 |
| Parakeet (par.filter_pairs) | — | 3.358 | — | 0.308 |
| Parakeet (loop, 1T) | — | 15.932 | — | 0.316 |
| SciPy (cKDTree.query_pairs) | — | 6.735 | — | 0.008 |
| Biotite (CellList) | — | 8.237 | — | 0.027 |
| Numba (parallel O(N^2)) | — | 4.943 | — | 1.876 |
| SciPy (cdist full matrix) | — | 111.104 | — | 0.113 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 187.783 | 204.114 | 0.977 | 0.680 |
| Parakeet (FASTQ text pairs to result) | 270.997 | 219.227 | 1.042 | 0.686 |
| Parakeet (read comprehension) | — | 209.904 | — | 0.771 |
| Parakeet (rolling loop, 1T) | — | 597.359 | — | 1.088 |
| Numba (parallel rolling) | — | 548.799 | — | 4.315 |
| Biotite (KmerAlphabet) | — | 5,677.778 | — | 11.642 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.496 | — | 1.167 | — |
| Parakeet (list[str] to result) | 9.284 | 5.553 | 0.358 | 0.225 |
| Parakeet (packed, multicore) | — | 1.763 | — | 0.955 |
| Parakeet (packed, 1T) | — | 10.691 | — | 0.627 |
| Numba (same unitig scoring, parallel) | — | 1.850 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.043 | — | 1.178 | — |
| Parakeet (list[str] to abundance) | 67.941 | 62.541 | 1.228 | 0.962 |
| Parakeet (rolling EC + EM, multicore) | — | 12.384 | — | 0.892 |
| Parakeet (k-mer + EM, multicore) | — | 156.857 | — | 0.810 |
| Parakeet (rolling EC + EM, 1T) | — | 87.864 | — | 0.891 |
| salmon quant (C++ CLI, multithreaded) | — | 806.907 | — | 0.797 |
| Numba (parallel EC + EM) | — | 78.336 | — | 5.630 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.921 | 1.831 |
| Parakeet (1T) | 25.178 | 0.028 |
| Numba (parallel, 32T) | 12.850 | 14.142 |
| isovar (openvax Python) | 17,230.827 | 16.661 |
| Python (pure reference) | 2,614.298 | 2.600 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic and indicator columns also have eager pandas references.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.507 | 0.602 |
| Parakeet (pandas, dense keys) | 3.039 | 1.014 |
| Parakeet (SeriesGroupBy .agg) | 2.949 | 0.710 |
| Parakeet (pandas, dynamic keys) | 29.785 | 1.031 |
| Parakeet (direct pd.DataFrame) | 44.852 | 0.048 |
| pandas (eager) | 28.550 | 0.033 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 28.601 | 0.781 |
| Parakeet (direct pd.DataFrame) | 39.367 | 0.047 |
| pandas (eager) | 22.725 | 0.033 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.902 | 1.012 |
| Parakeet (direct pd.DataFrame) | 15.363 | 0.022 |
| pandas (eager) | 10.379 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.227 | 0.363 |
| Parakeet (direct pd.DataFrame) | 6.672 | 0.007 |
| pandas (eager) | 5.428 | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.634 | 0.556 |
| Parakeet (direct pd.Series) | 5.199 | 0.005 |
| pandas (eager) | 25.065 | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.726 | 0.555 |
| Parakeet (direct pd.Series) | 8.502 | 0.014 |
| pandas (eager) | 30.259 | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.474 | 0.535 |
| pandas (eager, object str) | 19.763 | 0.026 |
| Parakeet (direct pd.Series Arrow) | 1.783 | 0.003 |
| pandas (eager, pyarrow str) | 20.580 | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 8.947 | 0.640 |
| Parakeet (direct pd.Series Float64) | 10.104 | 0.010 |
| pandas (eager) | 25.773 | 0.028 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 6.388 | 0.424 |
| Parakeet (direct pd.DataFrame) | 14.478 | 0.014 |
| pandas (eager) | 27.796 | 0.045 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.476 | 0.220 |
| Python class + NumPy (eager) | 4.067 | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.396 | 0.180 |
| Parakeet (Alphabet LUT) | 0.867 | 0.179 |
| Parakeet (loop, 1T) | 2.173 | 0.151 |
| NumPy (broadcast) | 21.878 | 0.020 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.587 | 0.587 |
| Parakeet (comprehension) | 0.547 | 0.386 |
| Parakeet (par.* combinators) | 0.630 | 0.373 |
| Parakeet (par.map) | 0.691 | 0.369 |
| Parakeet (for loop) | 0.660 | 0.377 |
| Numba (parallel) | 0.402 | 1.089 |
| Faiss (IndexFlatL2) | 0.060 | 0.004 |
| SciPy (cKDTree) | 7.911 | 0.010 |
| scikit-learn (brute) | 1.113 | 0.022 |
| PyKeOps | 0.080 | 5.003 |
| PyTorch (cdist) | 0.392 | 0.017 |
| NumPy | 14.290 | 0.017 |
| JAX jit (blocked GEMM) | 0.637 | 0.216 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.557 | 0.440 |
| Parakeet (par.nn helpers) | 1.423 | 0.301 |
| Parakeet (comprehension) | 0.812 | 0.281 |
| Parakeet (par.* combinators) | 1.528 | 0.303 |
| Parakeet (for loop) | 3.291 | 0.299 |
| Numba (parallel) | 0.685 | 1.665 |
| PyKeOps | 0.187 | 4.802 |
| SciPy (cdist) | 1.300 | 0.009 |
| PyTorch (cdist) | 0.667 | 0.008 |
| NumPy | 18.398 | 0.016 |
| JAX jit (blocked GEMM) | 2.017 | 0.095 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.488 | 0.002 |
| Parakeet (comprehension) | 1.543 | 0.001 |
| Parakeet (par.* combinators) | 1.527 | 0.001 |
| Parakeet (par.map) | 1.492 | 0.002 |
| Parakeet (for loop) | 1.475 | 0.002 |
| Numba (parallel) | 4.230 | 0.004 |
| Faiss (IndexFlatL2) | 0.687 | 0.003 |
| SciPy (cKDTree) | 12.846 | 0.020 |
| scikit-learn (brute) | 18.804 | 0.018 |
| PyKeOps | 2.212 | 0.006 |
| PyTorch (cdist) | 1.503 | 0.017 |
| NumPy | 293.232 | 0.296 |
| JAX jit (blocked GEMM) | 5.279 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.338 | 0.005 |
| Parakeet (par.nn helpers) | 4.559 | 0.005 |
| Parakeet (comprehension) | 3.309 | 0.003 |
| Parakeet (par.* combinators) | 4.346 | 0.004 |
| Parakeet (for loop) | 21.998 | 0.015 |
| Numba (parallel) | 6.215 | 0.009 |
| PyKeOps | 4.078 | 0.007 |
| SciPy (cdist) | 86.966 | 0.080 |
| PyTorch (cdist) | 16.115 | 0.030 |
| NumPy | 329.929 | 0.312 |
| JAX jit (blocked GEMM) | 11.440 | 0.138 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.042 | 0.286 |
| Parakeet (par.nn helpers) | 2.095 | 0.290 |
| Parakeet (par.* combinators) | 10.404 | 0.931 |
| PyTorch SDPA | 0.375 | 0.004 |
| NumPy | 6.756 | 0.013 |
| JAX jit (causal SDPA) | 3.318 | 0.108 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.191 | 0.272 |
| Parakeet (par.nn helpers) | 2.352 | 0.288 |
| Parakeet (par.* combinators) | 35.068 | 0.268 |
| PyTorch (cross_entropy) | 0.374 | 0.004 |
| NumPy | 3.503 | 0.009 |
| JAX jit (blocked logsumexp) | 3.383 | 0.164 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.634 | 0.269 |
| Parakeet (comprehension) | 0.708 | 0.272 |
| Parakeet (NumPy broadcast) | 0.771 | 0.264 |
| Parakeet (for loop) | 0.817 | 0.272 |
| Numba (parallel) | 0.610 | 2.315 |
| Numba (serial) | 0.269 | 0.362 |
| PyTorch (scatter_add) | 0.442 | 0.001 |
| NumPy | 0.673 | 0.001 |
| JAX jit (segment sum) | 0.755 | 0.086 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.29.3 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`23493424d780`](https://github.com/iskandr/parakeet/commit/23493424d78051dcf4723387e7037d2bcd533979).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-qa9otuCf0Qx5oh6Q92CSa6) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-8KNGKPWYazAUUCe3NdnpEz) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-yo4ZYSWxrJxlW4Ikey0uCP) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-KxuViqTIV36vc3t9Heo1xR) · [local_containers](https://modal.com/apps/iskandr/main/ap-1C15HlJfWpC8BkLTIZX1r8) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-cymL75AQk9WL6rOnXJ3f0d) · [index_networks](https://modal.com/apps/iskandr/main/ap-mxWuee0f1pRJ2Eb8PqB9cE) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-Feii1QhpMETBUaEdKKXsKJ) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-yUH2XSrtDTy0wBxlBguBYe) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-T4LSYJhUW7aTHlP2IN1HjZ) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-oHwgYaGfscdbjXK8GJ6aqt) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-JpvebvFEBSq7LE4Nypoott) · [torch_interop](https://modal.com/apps/iskandr/main/ap-JZvzdW50pOAPaf90FqyO6V) · [nanogpt](https://modal.com/apps/iskandr/main/ap-qZVELnGPkF4PlLuQLMwokS) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-3Ngrp9pA4HIg1QCgles9IF)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-NJzplvUMvovwqEaZJaTNdD) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-zaf0oDhFstyd3zVvchPrdr) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-FRaz1vdpW7M1OCaU7zZATd) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-AG8bBC4A6KKvokgc27H2VC) · [local_containers](https://modal.com/apps/iskandr/main/ap-ohAGxJoXHReuWDTJB83uqp) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-CcNpIPCqD7tIRuh59KReDw) · [index_networks](https://modal.com/apps/iskandr/main/ap-P81pEm51gfNqkqNS9DKGQA) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-3c5MXaGDoVcNOtMdkIv0h0) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-t1jpeh1106YNNzl0XBSH9a) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-fqCKw9tovQWFz7o1rjeim2) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-8qynHb7sPBoMhboyi1uAvJ) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-J1PfYDwVKguQCh9ltlcCIa) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-BOKGKgb0AtoEbUzyQU38pU) · [torch_interop](https://modal.com/apps/iskandr/main/ap-VO6IVuJmDAtaYr6Oi7uY8u) · [nanogpt](https://modal.com/apps/iskandr/main/ap-BbkKJpkDjzaxLIm0gOyyjZ) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-AbfwNAQHIDSPUoU5MEHydR)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.3/benchmarks)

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
| Parakeet (planned) | 0.195 | 0.720 | 0.666 | 0.486 |
| Parakeet (source order) | 213.675 | 22.457 | 1.036 | 0.216 |
| JAX jit (factored) | 0.165 | 0.828 | 0.192 | 0.303 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.175 | 0.662 | 0.455 | 0.208 |
| Parakeet (source order) | 0.719 | 0.573 | 0.357 | 0.188 |
| JAX jit (factored) | 0.200 | 0.225 | 0.171 | 0.090 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.132 | 0.727 | 0.449 | 0.221 |
| Parakeet (source order) | 0.974 | 1.074 | 0.418 | 0.204 |
| JAX jit (factored) | 0.191 | 0.431 | 0.127 | 0.070 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.305 | 1.349 | 0.581 | 0.187 |
| Parakeet (separate projections) | 0.342 | 1.080 | 0.554 | 0.009 |
| JAX jit (factored) | 0.352 | 3.468 | 2.920 | 0.070 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.311 | 2.578 | 0.582 | 0.658 |
| JAX jit (sorted segment reductions) | 0.480 | 5.286 | 0.279 | 0.460 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.672 | 1.421 | 0.394 | 0.492 |
| JAX jit (rolling hyperplanes) | 2.807 | 3.638 | 0.193 | 0.427 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.506 | 2.342 | 0.503 | 0.632 |
| Parakeet (Arrow input) | 5.960 | 5.851 | 0.353 | 0.236 |
| pandas Categorical | — | 0.075 | — | 0.002 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.305 | 1.263 | 0.288 | 0.222 |
| JAX jit (static dictionary) | 0.275 | 0.362 | 0.142 | 0.143 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.225 | 1.421 | 0.275 | 0.544 |
| JAX jit (packed gather) | 0.165 | 0.880 | 0.116 | 0.168 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.863 | 14.902 | 0.008 | 0.567 |
| PyTorch eager | 0.454 | 0.849 | 0.001 | 0.005 |
| torch.compile | 0.452 | 0.564 | 1.534 | 2.367 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 14.552 | 367.024 | 18.140 | 18.196 |
| PyTorch eager | 5.862 | 28.968 | 0.009 | 0.041 |
| torch.compile | 3.408 | 14.459 | 10.164 | 6.535 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 9.133 | 1.657 | 2.005 | 0.563 |
| PyTorch eager | 0.062 | 0.542 | 0.189 | 0.043 |
| torch.compile | 0.107 | 0.388 | 5.337 | 17.792 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.649 | 2.797 | 2.094 | 0.958 |
| xarray with CuPy | 0.601 | — | 0.366 | — |
| xarray with NumPy | — | 3.917 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.084 | 2.626 | 0.667 | 1.423 |
| xarray with CuPy | 0.822 | — | 0.128 | — |
| xarray with NumPy | — | 11.840 | — | 0.019 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.514 | 2.684 | 0.640 | 0.359 |
| CuPy sparse | 0.777 | — | 12.590 | — |
| SciPy sparse | — | 7.286 | — | 0.022 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.750 | 2.364 | 0.644 | 0.386 |
| CuPy | 2.390 | — | 8.451 | — |
| Parakeet (Arrow batch to result) | 2.826 | 3.510 | 0.005 | 0.010 |
| NumPy | — | 0.628 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 4.810 | 18.560 | 2.108 | 0.910 |
| CuPy | 0.774 | — | 5.285 | — |
| NumPy | — | 4.068 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.957 | 1.160 | 1.475 | 1.171 |
| CuPy | 0.791 | — | 6.686 | — |
| NumPy | — | 8.364 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.457 | 1.366 | 0.960 | 0.719 |
| CuPy | 0.453 | — | 1.129 | — |
| NumPy | — | 0.869 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.297 | 1.232 | 1.412 | 0.548 |
| CuPy | 0.267 | — | 0.297 | — |
| NumPy | — | 0.625 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.459 | 2.326 | 0.847 | 0.865 |
| CuPy | 0.809 | — | 0.092 | — |
| NumPy | — | 1.497 | — | 0.003 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.270 | 0.909 | 0.318 | 0.330 |
| CuPy | 0.113 | — | 0.407 | — |
| NumPy | — | 0.450 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.325 | 0.336 | 0.216 | 0.222 |
| RDKit bulk (CPU) | 0.025 | 0.052 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.771 | 12.433 | 0.009 | 0.012 |
| RDKit parse and bulk (CPU) | 5.188 | 6.888 | 0.005 | 0.007 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.3/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.211 | 0.485 | 0.299 | 0.524 |
| CuPy | 0.254 | — | 4.391 | — |
| NumPy | — | 6.170 | — | 0.009 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.206 | 0.426 | 0.210 | 0.200 |
| CuPy | 0.154 | — | 0.163 | — |
| NumPy | — | 0.832 | — | 0.001 |

<!-- end measurements -->
