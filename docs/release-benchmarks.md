# Release benchmarks

<a id="overview"></a>

Parakeet v1.31.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.31.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.651 | 411.530 | 0.674 | 1.137 |
| Parakeet (comprehension) | 29.663 | 437.768 | 0.582 | 0.835 |
| Parakeet (par.* combinators) | 31.639 | 441.708 | 0.583 | 0.888 |
| Parakeet (par.map) | 29.680 | 438.880 | 0.236 | 0.849 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.073 | — | 0.222 | — |
| torch.compile | 19.114 | — | 5.405 | — |
| torch.compile (broadcast) | 79.410 | — | 6.806 | — |
| JAX jit | 130.630 | — | 0.312 | — |
| JAX jit (blocked GEMM) | 24.838 | 838.977 | 1.901 | 1.246 |
| Faiss (IndexFlatL2) | 17.681 | 1,638.359 | 0.090 | 1.844 |
| PyKeOps | 42.822 | 1,212.521 | 0.154 | 6.587 |
| Numba (parallel) | — | 1,612.687 | — | 2.799 |
| SciPy (cKDTree) | — | 2,820.923 | — | 2.972 |
| scikit-learn (brute) | — | 10,191.229 | — | 10.354 |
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
| Parakeet (NumPy style) · untiled | 6.422 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.144 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.434 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.160 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.242 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.210 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.253 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.225 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.587 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.485 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.590 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.458 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.440 | 2,026.511 | 1.874 | 2.343 |
| Parakeet (par.nn helpers) | 68.606 | 1,920.760 | 0.334 | 2.253 |
| Parakeet (comprehension) | 68.308 | 1,472.187 | 1.001 | 1.730 |
| Parakeet (par.* combinators) | 68.580 | 1,931.901 | 0.333 | 2.380 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.598 | — | 0.093 | — |
| torch.compile | 37.245 | — | 3.754 | — |
| torch.compile (broadcast) | 97.431 | — | 3.048 | — |
| JAX jit | 149.928 | — | 7.068 | — |
| JAX jit (blocked GEMM) | 50.185 | 4,495.664 | 1.564 | 6.289 |
| PyKeOps | 46.752 | 2,455.465 | 0.137 | 7.352 |
| Numba (parallel) | — | 2,395.878 | — | 4.391 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.742 | 2,866.802 | 2.317 | 3.236 |
| Parakeet (par.nn helpers) | 27.921 | 2,876.448 | 0.349 | 3.226 |
| Parakeet (par.* combinators) | 46.613 | 5,672.787 | 2.919 | 6.739 |
| CuPy | 125.280 | — | 4.755 | — |
| PyTorch SDPA | 14.113 | 251.425 | 0.063 | 0.290 |
| torch.compile | 13.978 | — | 0.106 | — |
| JAX jit | 23.513 | — | 3.459 | — |
| JAX jit (causal SDPA) | 23.551 | 1,968.756 | 0.500 | 2.089 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.429 | 24.840 | 0.415 | 0.339 |
| Parakeet (comprehension) | 13.431 | 29.251 | 0.371 | 0.332 |
| Parakeet (NumPy broadcast) | 13.440 | 28.775 | 0.275 | 0.309 |
| Parakeet (for loop) | 13.437 | 29.154 | 0.312 | 0.304 |
| CuPy | 26.340 | — | 0.878 | — |
| PyTorch (scatter_add) | 26.353 | 84.858 | 0.064 | 0.090 |
| torch.compile | 13.210 | — | 0.829 | — |
| JAX jit | 13.043 | — | 0.154 | — |
| JAX jit (segment sum) | 16.568 | 62.816 | 0.137 | 0.158 |
| Numba (parallel) | — | 30.287 | — | 2.520 |
| Numba (serial) | — | 48.086 | — | 0.646 |
| NumPy | — | 129.304 | — | 0.129 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 96.012 | — | 2.159 | — |
| Parakeet (BFS->DFS, CUDA) | 94.629 | — | 1.819 | — |
| XGBoost (CUDA hist, 1 tree) | 8.150 | — | 0.096 | — |
| Parakeet (pure BFS, 1T) | — | 25.895 | — | 0.913 |
| Parakeet (pure BFS, multicore) | — | 16.351 | — | 0.955 |
| Parakeet (BFS->DFS, 1T) | — | 31.332 | — | 1.232 |
| Parakeet (BFS->DFS, multicore) | — | 17.646 | — | 1.391 |
| scikit-learn (HistGB) | — | 72.142 | — | 0.113 |
| LightGBM (1 tree) | — | 5.147 | — | 0.044 |
| XGBoost (hist, 1 tree) | — | 3.272 | — | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 54.457 | — | 0.055 | — |
| Parakeet (BFS->DFS, CUDA) | 54.455 | — | 0.054 | — |
| XGBoost (CUDA hist, 1 tree) | 9.598 | — | 0.024 | — |
| Parakeet (pure BFS, 1T) | — | 10.170 | — | 0.011 |
| Parakeet (pure BFS, multicore) | — | 6.322 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | — | 10.612 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | — | 6.115 | — | 0.006 |
| scikit-learn (HistGB) | — | 57.175 | — | 0.068 |
| LightGBM (1 tree) | — | 8.734 | — | 0.028 |
| XGBoost (hist, 1 tree) | — | 3.116 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.839 | 8,227.630 | 1.431 | 9.856 |
| Parakeet (par.nn helpers) | 37.759 | 8,544.353 | 0.238 | 8.230 |
| Parakeet (par.* combinators) | 88.462 | 142,029.896 | 1.448 | 139.217 |
| CuPy | 76.891 | — | 0.602 | — |
| PyTorch (cross_entropy) | 20.773 | 930.021 | 0.021 | 1.002 |
| torch.compile | 13.832 | — | 1.628 | — |
| JAX jit | 16.251 | — | 4.768 | — |
| JAX jit (blocked logsumexp) | 22.912 | 1,920.076 | 1.240 | 1.871 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.040 | 1.398 | 0.019 / 0.233 | 96 → 87 | 6.58e-05 |
| Medium | 4.268 | 4.525 | 0.030 / 0.073 | 178 → 149 | 6.67e-05 |
| Large | 13.890 | 15.256 | 2.463 / 1.628 | 307 → 193 | 5.59e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.644 | 35.065 | 0.574 | 0.138 | 0 | 0 | — |
| Parakeet functional FP32 | 4.905 | 40.274 | 12.775 | 10.464 | 9.3e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.448 | — | 17.603 | — | 7.7e-05 | — | 90 |
| Parakeet packed TF32 | 8.352 | — | 7.175 | — | 7.2e-05 | — | 124 |
| Parakeet resident TF32 | 1.114 | — | 11.728 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 1.040 | — | 8.168 | — | 7.2e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.643 | — | 16.751 | — | 7.4e-05 | — | 106 |
| torch.compile FP32 | 3.147 | 14.816 | 14.006 | 27.140 | 4.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.380 | — | 4.950 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 3.310 | — | 8.475 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.159 | 32.815 | 38.923 | 1.699 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.716 | — | 13.563 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.633 | 28.821 | 9.638 | 0.790 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.398 | — | 5.134 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 52.410 | — | 10.687 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.479 | 215.261 | 0.046 | 0.550 | 0 | 0 | — |
| Parakeet functional FP32 | 23.711 | 300.715 | 19.963 | 25.048 | 2.4e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.662 | — | 16.579 | — | 7.9e-05 | — | 161 |
| Parakeet packed TF32 | 48.065 | — | 10.507 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.697 | — | 28.139 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.268 | — | 18.579 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.855 | — | 22.808 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.669 | 164.663 | 10.268 | 13.400 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.218 | — | 7.898 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.409 | — | 8.571 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.902 | 266.888 | 53.793 | 1.560 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.381 | — | 17.869 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.709 | 260.799 | 15.344 | 1.187 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.525 | — | 6.973 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 376.231 | — | 27.536 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.015 | 1,215.115 | 0.140 | 1.988 | 0 | 0 | — |
| Parakeet functional FP32 | 103.810 | 1,497.482 | 42.443 | 49.647 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 24.476 | — | 35.642 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.064 | — | 20.859 | — | 8.1e-05 (6 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.862 | — | 54.689 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 13.890 | — | 35.655 | — | 8.1e-05 (4 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 28.272 | — | 48.023 | — | 8.1e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.308 | 537.407 | 14.590 | 17.100 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.882 | — | 11.192 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.728 | — | 9.888 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.116 | 1,010.032 | 53.153 | 2.244 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.812 | — | 19.061 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.258 | 1,060.490 | 16.809 | 2.313 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.256 | — | 8.717 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,541.891 | — | 52.020 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.31.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.820 | 0.497 |
| Parakeet TF32 PTX | 8.254 | 27.771 |
| Parakeet TF32 NVRTC | 6.810 | 26.035 |
| Parakeet TF32 nvcc | 6.968 | 25.973 |
| torch.compile FP32 | 8.260 | 12.102 |
| torch.compile TF32 | 4.710 | 7.090 |
| torch.compile SDPA TF32 | 4.752 | 7.442 |
| JAX jit FP32 | 9.351 | 49.420 |
| JAX jit TF32 | 4.806 | 16.184 |
| JAX tuned (QKV + SDPA) FP32 | 8.262 | 14.616 |
| JAX tuned (QKV + SDPA) TF32 | 4.279 | 6.355 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.843 | 1,434.916 | 0.401 | 3.212 |
| Parakeet (2D comprehension) | 25.149 | 1,272.441 | 0.368 | 1.413 |
| PyTorch (CUDA eager) | 301.829 | — | 0.375 | — |
| PyTorch (CUDA torch.compile) | 16.262 | — | 75.426 | — |
| JAX (CUDA jit) | 27.168 | — | 4.293 | — |
| Numba (parallel) | — | 1,139.837 | — | 2.566 |
| PyTorch (shifted stencil) | — | 31,452.982 | — | 46.353 |
| JAX (jit shifted stencil) | — | 6,225.983 | — | 6.377 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 44.681 | 766.167 | 1.583 | 1.320 |
| Parakeet (online parfor, O(N) mem) | 1,171.190 | 1,235.411 | 1.447 | 1.486 |
| PyTorch (CUDA eager) | 46.441 | — | 0.256 | — |
| PyTorch (CUDA torch.compile) | 15.935 | — | 18.380 | — |
| JAX (CUDA jit) | 12.308 | — | 4.049 | — |
| SciPy (cdist + logsumexp) | — | 24,405.521 | — | 23.350 |
| Numba (parallel online) | — | 1,261.482 | — | 3.183 |
| PyTorch (cdist + logsumexp) | — | 2,905.710 | — | 2.920 |
| JAX (jit + logsumexp) | — | 1,681.750 | — | 2.180 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.301 | 655.555 | 0.233 | 0.894 |
| Parakeet (NumPy vectorized) | 9.577 | 642.753 | 0.427 | 1.149 |
| PyTorch (CUDA eager) | 871.213 | — | 0.872 | — |
| JAX (CUDA jit) | 34.357 | — | 0.147 | — |
| NumPy (vectorized RK4) | — | 34,153.105 | — | 40.748 |
| Numba (parallel) | — | 614.894 | — | 1.219 |
| PyTorch (vectorized RK4) | — | 12,444.658 | — | 11.708 |
| JAX (jit + fori_loop) | — | 5,750.685 | — | 5.997 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 846.544 | 1,075.993 | 1.062 | 1.413 |
| Parakeet (par.value_and_grad) | 74.455 | 3,837.045 | 0.701 | 4.243 |
| Parakeet (closed-form grad) | 73.096 | 3,584.465 | 0.705 | 4.144 |
| PyTorch (CUDA autograd) | 35.039 | — | 0.089 | — |
| JAX (CUDA jit + value_and_grad) | 31.141 | — | 0.346 | — |
| NumPy (vectorized GD) | — | 2,624.195 | — | 2.464 |
| Numba (parallel) | — | 1,257.313 | — | 2.693 |
| PyTorch (autograd GD) | — | 6,700.430 | — | 6.609 |
| JAX (jit + value_and_grad) | — | 5,388.899 | — | 5.584 |
| scikit-learn (L-BFGS solver) | — | 661.693 | — | 0.650 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.255 | 23.654 | 0.294 | 0.701 |
| JAX (sorted segment sum) | 6.498 | — | 0.141 | — |
| Parakeet (comprehension) | — | 19.469 | — | 0.373 |
| Parakeet (loop, 1T) | — | 21.893 | — | 0.359 |
| SciPy (scipy.sparse CSR) | — | 58.659 | — | 0.062 |
| Numba (parallel) | — | 39.164 | — | 1.277 |
| PyTorch (sparse CSR mm) | — | 25.996 | — | 0.076 |
| JAX (jit segment_sum) | — | 194.729 | — | 0.465 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.453 | 2.050 | 0.297 | 0.261 |
| JAX (batched anti-diagonals) | 3.656 | — | 0.121 | — |
| Parakeet (loop, 1T) | — | 28.713 | — | 0.263 |
| Numba (parallel) | — | 2.947 | — | 1.304 |
| NumPy (anti-diagonal batched) | — | 1,086.736 | — | 1.084 |
| PyTorch (anti-diagonal batched) | — | 176.497 | — | 0.183 |
| JAX (vmap + lax.scan) | — | 68.075 | — | 0.448 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.281 | 2.825 | 0.339 | 0.327 |
| JAX (jit + lax.scan) | 2.955 | 40.982 | 0.116 | 0.258 |
| NumPy (batched vectorized) | — | 408.010 | — | 0.410 |
| Numba (parallel) | — | 4.211 | — | 1.755 |
| PyTorch (batched vectorized) | — | 82.580 | — | 0.092 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.239 | 19.708 | 0.304 | 2.054 |
| Parakeet (par.map) | 0.247 | — | 0.235 | — |
| Parakeet (comprehension) | 0.242 | 19.167 | 0.227 | 0.223 |
| PyTorch (torch.compile) | 0.128 | — | 2.222 | — |
| PyTorch (eager) | 0.659 | — | 0.054 | — |
| JAX (jit) | 0.252 | — | 0.143 | — |
| Parakeet (par operators) | — | 18.886 | — | 0.237 |
| Parakeet (loop, 1T) | — | 17.930 | — | 0.218 |
| NumPy (broadcast) | — | 183.470 | — | 0.178 |
| Numba (parallel) | — | 4.191 | — | 1.019 |
| Numba (1T) | — | 87.056 | — | 0.345 |
| PyTorch (CPU) | — | 48.204 | — | 0.146 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.198 | — | 0.231 | — |
| Parakeet (comprehension) | 0.209 | 3.981 | 0.252 | 0.207 |
| JAX (jit) | 4.224 | — | 0.097 | — |
| Parakeet (par operators) | — | 3.805 | — | 0.248 |
| Parakeet (loop, 1T) | — | 91.616 | — | 0.284 |
| NumPy (vectorized) | — | 1,631.529 | — | 1.882 |
| Numba (parallel) | — | 7.265 | — | 0.690 |
| Numba (1T) | — | 85.782 | — | 0.312 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.110 | — | 0.216 | — |
| Parakeet (NumPy) | 2.356 | 23.836 | 1.576 | 0.593 |
| Parakeet (comprehension) | 9.308 | 4.318 | 1.611 | 0.282 |
| PyTorch (torch.compile) | 0.418 | — | 0.993 | — |
| JAX (jit) | 0.414 | — | 1.610 | — |
| Parakeet (par operators) | — | 2.820 | — | 0.227 |
| Parakeet (loop, 1T) | — | 60.001 | — | 0.314 |
| NumPy (broadcast) | — | 1,060.866 | — | 1.070 |
| Numba (parallel) | — | 4.060 | — | 0.588 |
| PyTorch (broadcast) | — | 105.041 | — | 0.100 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.950 | 15.311 | 0.457 | 0.444 |
| Parakeet (par.parfor) | 24.196 | — | 0.282 | — |
| Parakeet (comprehension) | 0.730 | 16.102 | 0.294 | 0.353 |
| PyTorch (torch.compile) | 0.275 | — | 2.639 | — |
| JAX (jit) | 2.096 | — | 0.061 | — |
| Parakeet (par operators) | — | 7.965 | — | 0.324 |
| Parakeet (loop, 1T) | — | 58.988 | — | 0.351 |
| NumPy (slicing) | — | 25.679 | — | 0.028 |
| Numba (parallel) | — | 8.204 | — | 0.530 |
| PyTorch (conv2d) | — | 40.041 | — | 0.092 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.560 | — | 0.235 | — |
| JAX (associative_scan) | 0.741 | — | 1.287 | — |
| Parakeet (parallel scan) | — | 14.634 | — | 0.283 |
| Parakeet (SciPy lfilter) | — | 3.118 | — | 0.299 |
| Parakeet (1T) | — | 36.231 | — | 0.264 |
| SciPy (lfilter) | — | 66.897 | — | 0.067 |
| Numba (1T) | — | 20.259 | — | 0.184 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.128 | 14.892 | 0.673 | 0.580 |
| Parakeet (comprehension) | 4.122 | 18.067 | 0.579 | 0.569 |
| PyTorch (torch.compile) | 0.360 | — | 1.457 | — |
| JAX (jit) | 0.776 | — | 0.412 | — |
| Parakeet (loop, 1T) | — | 321.218 | — | 0.791 |
| NumPy (matmul + add.at) | — | 127.876 | — | 0.134 |
| Numba (parallel) | — | 13.512 | — | 3.368 |
| PyTorch (cdist + scatter) | — | 22.779 | — | 0.042 |
| scikit-learn (KMeans, 1 iter) | — | 69.719 | — | 0.120 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.31.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 7.987 | — | 0.402 | — |
| Parakeet (Biotite sequences to score) | 26.393 | 5.002 | 0.518 | 0.632 |
| Parakeet (score-only, multicore) | — | 1.546 | — | 0.442 |
| Parakeet (traceback, multicore) | — | 1.627 | — | 0.642 |
| Parakeet (traceback, 1T) | — | 14.434 | — | 0.576 |
| Biopython (C PairwiseAligner) | — | 16.032 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.243 | — | 0.026 |
| parasail (C SIMD) | — | 13.675 | — | 0.013 |
| Numba (parallel) | — | 1.463 | — | 1.369 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.690 | — | 0.497 | — |
| Parakeet (list[str] to result) | 44.556 | 2.625 | 0.483 | 0.349 |
| Parakeet (pandas Arrow strings to result) | 44.433 | 1.986 | 0.318 | 0.319 |
| Parakeet (Myers, multicore) | — | 0.910 | — | 0.642 |
| Parakeet (Myers, 1T) | — | 4.707 | — | 0.250 |
| Parakeet (naive DP, multicore) | — | 4.706 | — | 0.298 |
| edlib (C++ Myers) | — | 7.468 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.107 | — | 0.005 |
| Numba (parallel) | — | 0.872 | — | 2.866 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.652 | — | 1.276 | — |
| PyTorch (torch.compile float32) | 0.746 | — | 2.187 | — |
| Parakeet (tiled, multicore) | — | 38.833 | — | 4.498 |
| Parakeet (tiled, 1T) | — | 64.159 | — | 0.539 |
| Parakeet (naive loop, 1T) | — | 71.725 | — | 0.280 |
| RDKit (C++ BulkTanimoto) | — | 398.883 | — | 0.400 |
| Numba (parallel) | — | 3.411 | — | 0.887 |
| SciPy (cdist jaccard) | — | 8,013.746 | — | 7.911 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.298 | — | 3.587 | — |
| Parakeet (comprehension) | 1.551 | — | 3.712 | — |
| Parakeet (Biotite atoms to result) | 1.949 | — | 3.805 | — |
| PyTorch (batched SVD) | 1.557 | 8.140 | 0.660 | 0.085 |
| Parakeet (par.map, multicore) | — | 1.515 | — | 3.650 |
| Parakeet (comprehension, multicore) | — | 1.654 | — | 3.815 |
| Parakeet (naive loop, 1T) | — | 15.928 | — | 2.548 |
| NumPy (batched SVD) | — | 27.197 | — | 0.031 |
| Biotite (batched f32) | — | 27.008 | — | 0.028 |
| Parakeet (Biotite structures to result) | — | 2.857 | — | 3.404 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.441 | — | 0.254 | — |
| PyTorch (scatter_add) | 0.815 | — | 0.025 | — |
| Parakeet (scatter, multicore) | — | 21.467 | — | 0.358 |
| Parakeet (scatter, 1T) | — | 23.164 | — | 0.255 |
| Parakeet (naive loop, 1T) | — | 22.382 | — | 0.258 |
| NumPy (6× bincount) | — | 40.732 | — | 0.046 |
| Numba (1T) | — | 8.359 | — | 0.302 |
| Numba (parallel) | — | 107.810 | — | 3.439 |
| PyTorch (scatter) | — | 24.908 | — | 0.043 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.214 | 1.400 | 0.551 | 0.412 |
| Parakeet (par.parfor) | 0.219 | 1.385 | 0.341 | 0.333 |
| Parakeet (NumPy) | 0.466 | 7.238 | 1.879 | 2.141 |
| Parakeet (Biotite atoms to result) | 1.675 | — | 4.875 | — |
| PyTorch (torch.compile) | 0.075 | — | 1.316 | — |
| JAX (jit) | 0.234 | — | 0.304 | — |
| Parakeet (loop, 1T) | — | 10.820 | — | 0.326 |
| NumPy (broadcast) | — | 34.013 | — | 0.038 |
| Biotite (dihedral) | — | 45.176 | — | 0.044 |
| Numba (parallel) | — | 1.416 | — | 1.412 |
| PyTorch (vectorized) | — | 12.907 | — | 0.021 |
| Parakeet (Biotite backbone to result) | — | 9.974 | — | 5.152 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.654 | — | 0.385 | — |
| Parakeet (filter_pairs) | 2.011 | — | 0.316 | — |
| Parakeet (Biotite atoms to result) | 4.034 | 4.966 | 0.392 | 0.419 |
| PyTorch (cdist + nonzero) | 0.830 | — | 0.034 | — |
| Parakeet (cell list, multicore) | — | 2.195 | — | 0.889 |
| Parakeet (filtered comprehension) | — | 2.507 | — | 0.319 |
| Parakeet (par.filter_pairs) | — | 3.393 | — | 0.309 |
| Parakeet (loop, 1T) | — | 15.432 | — | 0.306 |
| SciPy (cKDTree.query_pairs) | — | 5.708 | — | 0.006 |
| Biotite (CellList) | — | 7.930 | — | 0.015 |
| Numba (parallel O(N^2)) | — | 5.780 | — | 1.644 |
| SciPy (cdist full matrix) | — | 147.550 | — | 0.138 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 130.181 | 202.686 | 0.642 | 0.752 |
| Parakeet (FASTQ text pairs to result) | 174.082 | 242.443 | 0.659 | 0.753 |
| Parakeet (read comprehension) | — | 206.731 | — | 0.775 |
| Parakeet (rolling loop, 1T) | — | 568.497 | — | 0.976 |
| Numba (parallel rolling) | — | 542.012 | — | 4.167 |
| Biotite (KmerAlphabet) | — | 5,823.564 | — | 10.623 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.010 | — | 0.726 | — |
| Parakeet (list[str] to result) | 7.667 | 5.245 | 0.237 | 0.227 |
| Parakeet (packed, multicore) | — | 2.431 | — | 0.976 |
| Parakeet (packed, 1T) | — | 10.482 | — | 0.671 |
| Numba (same unitig scoring, parallel) | — | 1.708 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 5.688 | — | 0.753 | — |
| Parakeet (list[str] to abundance) | 33.687 | 61.677 | 0.788 | 0.877 |
| Parakeet (rolling EC + EM, multicore) | — | 10.012 | — | 0.812 |
| Parakeet (k-mer + EM, multicore) | — | 140.597 | — | 0.741 |
| Parakeet (rolling EC + EM, 1T) | — | 76.588 | — | 0.750 |
| salmon quant (C++ CLI, multithreaded) | — | 1,032.924 | — | 1.039 |
| Numba (parallel EC + EM) | — | 75.263 | — | 6.084 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.827 | 5.459 | 2.651 | 1.377 |
| Parakeet (par.parfor, 32T) | — | 4.269 | — | 1.806 |
| Parakeet (1T) | — | 26.021 | — | 0.033 |
| Numba (parallel, 32T) | — | 14.174 | — | 13.322 |
| isovar (openvax Python) | — | 15,561.726 | — | 15.880 |
| Python (pure reference) | — | 2,443.811 | — | 2.438 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.187 | 2.156 | 0.586 | 0.641 |
| Parakeet (pandas, dense keys) | 1.775 | 3.953 | 0.534 | 1.103 |
| Parakeet (SeriesGroupBy .agg) | 1.803 | 3.657 | 0.385 | 0.718 |
| Parakeet (pandas, dynamic keys) | 10.912 | 66.632 | 0.834 | 0.919 |
| Parakeet (direct pd.DataFrame) | 12.686 | 64.932 | 0.014 | 0.078 |
| pandas (eager) | — | 25.832 | — | 0.030 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.457 | 51.443 | 0.812 | 0.822 |
| Parakeet (direct pd.DataFrame) | 38.394 | 78.193 | 0.038 | 0.064 |
| pandas (eager) | — | 17.428 | — | 0.035 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.450 | 18.818 | 0.724 | 1.173 |
| Parakeet (direct pd.DataFrame) | 10.184 | 24.071 | 0.012 | 0.059 |
| pandas (eager) | — | 8.540 | — | 0.041 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.272 | 2.937 | 0.294 | 0.401 |
| Parakeet (direct pd.DataFrame) | 3.862 | 9.189 | 0.007 | 0.011 |
| pandas (eager) | — | 5.041 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.789 | 4.167 | 0.314 | 0.987 |
| Parakeet (direct pd.Series) | 7.953 | 6.476 | 0.010 | 0.008 |
| pandas (eager) | — | 24.067 | — | 0.041 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.730 | 29.548 | 0.576 | 0.668 |
| Parakeet (direct pd.Series) | 14.669 | 10.226 | 0.013 | 0.027 |
| pandas (eager) | — | 27.493 | — | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.170 | 1.946 | 0.322 | 0.457 |
| Parakeet (direct pd.Series Arrow) | 1.472 | 2.437 | 0.003 | 0.007 |
| pandas (eager, object str) | — | 18.007 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 18.417 | — | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.431 | 14.146 | 0.408 | 0.929 |
| Parakeet (direct pd.Series Float64) | 7.833 | 13.300 | 0.010 | 0.013 |
| pandas (eager) | — | 26.796 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.665 | 4.869 | 0.354 | 0.402 |
| Parakeet (direct pd.DataFrame) | 3.944 | 10.352 | 0.004 | 0.012 |
| pandas (eager) | — | 33.144 | — | 0.041 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.105 | 0.637 | 0.204 | 0.262 |
| Python class + NumPy (eager) | — | 1.809 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.373 | 2.550 | 0.178 | 0.213 |
| Parakeet (Alphabet LUT) | 1.437 | 1.095 | 0.174 | 0.219 |
| Parakeet (loop) | 1.136 | — | 0.177 | — |
| Parakeet (loop, 1T) | — | 0.739 | — | 0.265 |
| NumPy (broadcast) | — | 17.569 | — | 0.020 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.270 | 2.463 | 1.202 | 1.195 |
| pandas (eager) | — | 0.448 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.606 | 5.503 | 0.270 | 0.347 |
| pandas (eager) | — | 4.527 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.131 | 2.159 | 0.306 | 0.447 |
| pandas (eager) | — | 5.915 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.606 | 0.639 |
| Parakeet (comprehension) | 0.564 | 0.399 |
| Parakeet (par.* combinators) | 0.618 | 0.396 |
| Parakeet (par.map) | 0.560 | 0.394 |
| Parakeet (for loop) | 0.552 | 0.388 |
| Numba (parallel) | 0.318 | 1.089 |
| Faiss (IndexFlatL2) | 0.061 | 0.005 |
| SciPy (cKDTree) | 8.917 | 0.009 |
| scikit-learn (brute) | 1.152 | 0.021 |
| PyKeOps | 0.087 | 5.420 |
| PyTorch (cdist) | 0.385 | 0.017 |
| NumPy | 15.752 | 0.018 |
| JAX jit (blocked GEMM) | 0.590 | 0.232 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.258 | 0.462 |
| Parakeet (par.nn helpers) | 1.201 | 0.332 |
| Parakeet (comprehension) | 0.856 | 0.285 |
| Parakeet (par.* combinators) | 1.217 | 0.305 |
| Parakeet (for loop) | 3.120 | 0.316 |
| Numba (parallel) | 0.705 | 1.934 |
| PyKeOps | 0.189 | 4.867 |
| SciPy (cdist) | 1.518 | 0.008 |
| PyTorch (cdist) | 0.796 | 0.002 |
| NumPy | 16.962 | 0.019 |
| JAX jit (blocked GEMM) | 2.313 | 0.131 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.436 | 0.007 |
| Parakeet (comprehension) | 1.483 | 0.002 |
| Parakeet (par.* combinators) | 1.492 | 0.002 |
| Parakeet (par.map) | 1.495 | 0.002 |
| Parakeet (for loop) | 1.425 | 0.002 |
| Numba (parallel) | 4.432 | 0.005 |
| Faiss (IndexFlatL2) | 0.943 | 0.003 |
| SciPy (cKDTree) | 12.991 | 0.021 |
| scikit-learn (brute) | 18.270 | 0.020 |
| PyKeOps | 2.198 | 0.012 |
| PyTorch (cdist) | 6.405 | 0.018 |
| NumPy | 318.854 | 0.319 |
| JAX jit (blocked GEMM) | 5.122 | 0.090 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.392 | 0.006 |
| Parakeet (par.nn helpers) | 4.382 | 0.005 |
| Parakeet (comprehension) | 3.115 | 0.004 |
| Parakeet (par.* combinators) | 4.275 | 0.004 |
| Parakeet (for loop) | 21.980 | 0.016 |
| Numba (parallel) | 5.131 | 0.012 |
| PyKeOps | 4.269 | 0.008 |
| SciPy (cdist) | 60.605 | 0.065 |
| PyTorch (cdist) | 6.127 | 0.117 |
| NumPy | 342.996 | 0.331 |
| JAX jit (blocked GEMM) | 11.716 | 0.126 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.940 | 0.343 |
| Parakeet (par.nn helpers) | 1.838 | 0.312 |
| Parakeet (par.* combinators) | 10.695 | 1.004 |
| PyTorch SDPA | 0.370 | 0.004 |
| NumPy | 5.544 | 0.020 |
| JAX jit (causal SDPA) | 3.535 | 0.109 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.252 | 0.293 |
| Parakeet (par.nn helpers) | 2.192 | 0.303 |
| Parakeet (par.* combinators) | 39.459 | 0.297 |
| PyTorch (cross_entropy) | 0.384 | 0.004 |
| NumPy | 3.776 | 0.011 |
| JAX jit (blocked logsumexp) | 3.601 | 0.175 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.683 | 0.297 |
| Parakeet (comprehension) | 0.686 | 0.289 |
| Parakeet (NumPy broadcast) | 0.711 | 0.296 |
| Parakeet (for loop) | 0.771 | 0.309 |
| Numba (parallel) | 0.614 | 3.373 |
| Numba (serial) | 0.263 | 0.378 |
| PyTorch (scatter_add) | 0.450 | 0.002 |
| NumPy | 0.708 | 0.001 |
| JAX jit (segment sum) | 0.924 | 0.104 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.31.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`d49da457f21e`](https://github.com/iskandr/parakeet/commit/d49da457f21e10ca7d3dbedb1fdd806ff8246e13).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-89carfk6W4sRz3bySUlV0o) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-fpg2ljBN66FTJMKIWJOGak) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-XLQJ52AyUfbUKFIv811H1I) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-lTjW6QGs9MD7qy0iPei7Ot) · [local_containers](https://modal.com/apps/iskandr/main/ap-cPAzW83dd4NmLy5S8hsHC5) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-fI2fnslvyvjPx9FyaDaXqX) · [index_networks](https://modal.com/apps/iskandr/main/ap-N2x6B122b67XlehM65rX89) · [isovar](https://modal.com/apps/iskandr/main/ap-ygBnfO3bz6OEnqIInA8CaF) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-QsKcWWoMYTTRUbUuMCg8yn) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-5CeGYqigj1Hlydr7ouzuRc) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-5xCQ0rzj4LtdUUDZkmmRjT) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-UuerVH3E4IyA2qNsIDYBhy) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-IgqMEP6ysNNZcEozoS0uIY) · [pandas](https://modal.com/apps/iskandr/main/ap-SGHqMBLrrq9u12FwM1SIRy) · [torch_interop](https://modal.com/apps/iskandr/main/ap-lsl94OwFHoeZToVa6OO6ae) · [nanogpt](https://modal.com/apps/iskandr/main/ap-vATGxka4kthOtWNQ1U05nW) · [trees](https://modal.com/apps/iskandr/main/ap-bk09KTMKCC4Lfga7Y0nlLo) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-VcJPSjEhSibO3u3i4kcyvT)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-Ayo5HfpTcfXMmCTbufmvBj) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-vjDTZCKs6ctzeZQhIoYkBj) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-u7ANsMom0hAP04GBJHbY7A) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-itf4BkBO1JxjNUlyB6UAl2) · [local_containers](https://modal.com/apps/iskandr/main/ap-6Gyx5Mn7OmAQpN3Kvc9Nzf) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-Kh0Ng7ClxjQVQet8qYdTzY) · [index_networks](https://modal.com/apps/iskandr/main/ap-ScgtLMdoq7VaXkhhZHZRyn) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-b8C6V39WAFGLS35HuQR1C6) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-dEfRVmcsgVpuxputhZXlIy) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-Xux3EnNGt08kyKnFXa5q8T) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-JC69oQAJtGxQy6p9uBim3c) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-3BiyGYafVHLwPucDYcHYSO) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-I0s1PGT1uI6AfCQ1xE2Tg9) · [torch_interop](https://modal.com/apps/iskandr/main/ap-PBSV5CmhOftsp1D9fd0NgY) · [nanogpt](https://modal.com/apps/iskandr/main/ap-RXSAYlZTleVmNF87ZfIpzq) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-1CHzQM2BJOqvEpKkm4ZeYW)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.31.0/benchmarks)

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
| Parakeet (planned) | 0.185 | 0.712 | 0.700 | 0.676 |
| Parakeet (source order) | 213.664 | 22.601 | 1.070 | 0.236 |
| JAX jit (factored) | 0.179 | 0.580 | 0.181 | 0.377 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.181 | 0.760 | 0.474 | 0.219 |
| Parakeet (source order) | 0.721 | 0.638 | 0.379 | 0.191 |
| JAX jit (factored) | 0.169 | 0.164 | 0.128 | 0.086 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.140 | 0.648 | 0.471 | 0.240 |
| Parakeet (source order) | 0.821 | 0.990 | 0.439 | 0.214 |
| JAX jit (factored) | 0.171 | 0.516 | 0.138 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.262 | 1.074 | 0.629 | 0.191 |
| Parakeet (separate projections) | 0.298 | 0.989 | 0.613 | 0.009 |
| JAX jit (factored) | 0.292 | 3.402 | 3.483 | 0.066 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.216 | 2.818 | 0.547 | 0.282 |
| StableHLO (JAX PJRT) | 0.277 | 0.712 | 1.057 | 0.076 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.155 | — | 0.205 | — |
| Parakeet (NVRTC) | 0.145 | — | 0.082 | — |
| JAX jit | 0.165 | 1.166 | 0.077 | 0.017 |
| Parakeet (CPU) | — | 0.283 | — | 0.276 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.403 | 2.672 | 0.809 | 0.661 |
| JAX jit (sorted segment reductions) | 0.683 | 6.460 | 0.631 | 0.469 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.869 | 2.219 | 0.310 | 0.214 |
| JAX jit (rolling hyperplane JVP) | 3.198 | 7.472 | 0.127 | 0.291 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.699 | 1.394 | 0.399 | 0.478 |
| JAX jit (rolling hyperplanes) | 2.807 | 3.787 | 0.184 | 0.357 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.963 | 1.491 | 0.491 | 0.521 |
| Parakeet (Arrow input) | 4.709 | 5.019 | 0.320 | 0.226 |
| pandas Categorical | — | 0.050 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.228 | 0.954 | 0.283 | 0.192 |
| JAX jit (static dictionary) | 0.307 | 0.336 | 0.131 | 0.103 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.284 | 1.112 | 0.334 | 0.460 |
| JAX jit (packed gather) | 0.254 | 0.724 | 0.117 | 0.137 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.602 | 16.074 | 0.004 | 0.658 |
| PyTorch eager | 0.407 | 1.002 | 0.001 | 0.005 |
| torch.compile | 0.369 | 0.479 | 1.290 | 2.443 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 12.429 | 191.542 | 17.170 | 18.806 |
| PyTorch eager | 5.084 | 32.141 | 0.007 | 0.130 |
| torch.compile | 2.048 | 13.855 | 8.783 | 7.480 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.681 | 1.494 | 1.704 | 0.590 |
| PyTorch eager | 0.068 | 0.290 | 0.143 | 0.030 |
| torch.compile | 0.113 | 0.315 | 4.441 | 20.105 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.648 | 2.555 | 2.186 | 0.803 |
| xarray with CuPy | 0.592 | — | 0.375 | — |
| xarray with NumPy | — | 3.585 | — | 0.009 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.092 | 2.812 | 0.674 | 1.231 |
| xarray with CuPy | 0.820 | — | 0.132 | — |
| xarray with NumPy | — | 9.575 | — | 0.016 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.363 | 3.353 | 0.469 | 0.405 |
| CuPy sparse | 0.550 | — | 8.866 | — |
| SciPy sparse | — | 7.480 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.560 | 2.816 | 0.465 | 0.489 |
| CuPy | 1.689 | — | 6.130 | — |
| Parakeet (Arrow batch to result) | 1.984 | 4.029 | 0.003 | 0.003 |
| NumPy | — | 0.743 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 6.512 | 26.696 | 2.354 | 1.159 |
| CuPy | 0.914 | — | 5.850 | — |
| NumPy | — | 5.139 | — | 0.009 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.794 | 1.175 | 1.292 | 1.128 |
| CuPy | 0.733 | — | 5.747 | — |
| NumPy | — | 8.650 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.378 | 1.274 | 0.908 | 0.671 |
| CuPy | 0.401 | — | 0.997 | — |
| NumPy | — | 0.794 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.272 | 1.101 | 1.213 | 0.470 |
| CuPy | 0.254 | — | 0.263 | — |
| NumPy | — | 0.508 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.418 | 2.085 | 0.792 | 0.735 |
| CuPy | 0.696 | — | 0.085 | — |
| NumPy | — | 1.366 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.251 | 0.847 | 0.292 | 0.264 |
| CuPy | 0.102 | — | 0.358 | — |
| NumPy | — | 0.373 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.282 | 0.232 | 0.203 | 0.186 |
| RDKit bulk (CPU) | 0.023 | 0.034 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.415 | 9.412 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.005 | 5.862 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.31.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.345 | 1.192 | 0.544 | 0.555 |
| JAX ragged_dot | 0.410 | 5.475 | 3.498 | 0.203 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.267 | 0.684 | 0.285 | 0.227 |
| CuPy | 0.435 | — | 6.173 | — |
| NumPy | — | 1.627 | — | 0.005 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.286 | 0.500 | 0.269 | 0.205 |
| CuPy | 0.263 | — | 0.219 | — |
| NumPy | — | 0.973 | — | 0.002 |

<!-- end measurements -->
