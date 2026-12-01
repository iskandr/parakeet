# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.11 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.11) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.191 | 418.723 | 0.648 | 1.093 |
| Parakeet (comprehension) | 30.195 | 451.590 | 0.548 | 0.892 |
| Parakeet (par.* combinators) | 32.403 | 420.089 | 0.554 | 0.840 |
| Parakeet (par.map) | 30.218 | 432.419 | 0.228 | 0.815 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.271 | — | 0.234 | — |
| torch.compile | 17.845 | — | 4.800 | — |
| torch.compile (broadcast) | 73.785 | — | 6.682 | — |
| JAX jit | 130.108 | — | 0.338 | — |
| JAX jit (blocked GEMM) | 25.483 | 680.504 | 1.800 | 1.086 |
| Faiss (IndexFlatL2) | 18.336 | 1,071.487 | 0.090 | 1.333 |
| PyKeOps | 42.638 | 1,195.482 | 0.154 | 6.285 |
| Numba (parallel) | — | 1,619.164 | — | 2.829 |
| SciPy (cKDTree) | — | 2,797.106 | — | 3.164 |
| scikit-learn (brute) | — | 10,142.256 | — | 10.217 |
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
| Parakeet (NumPy style) · untiled | 7.861 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.136 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.878 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.146 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.154 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.189 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.166 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.198 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.245 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.430 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.263 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.435 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.091 | 1,885.370 | 2.004 | 2.378 |
| Parakeet (par.nn helpers) | 68.117 | 1,873.620 | 0.323 | 2.184 |
| Parakeet (comprehension) | 67.873 | 1,371.036 | 0.970 | 1.714 |
| Parakeet (par.* combinators) | 68.083 | 1,862.715 | 0.320 | 2.197 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.604 | — | 0.089 | — |
| torch.compile | 34.337 | — | 3.439 | — |
| torch.compile (broadcast) | 91.152 | — | 2.793 | — |
| JAX jit | 148.332 | — | 7.863 | — |
| JAX jit (blocked GEMM) | 48.758 | 4,677.772 | 1.535 | 6.475 |
| PyKeOps | 46.431 | 2,363.209 | 0.132 | 7.240 |
| Numba (parallel) | — | 2,317.859 | — | 4.182 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.807 | 2,938.726 | 2.188 | 3.260 |
| Parakeet (par.nn helpers) | 27.685 | 2,922.508 | 0.326 | 3.331 |
| Parakeet (par.* combinators) | 46.621 | 5,671.516 | 2.748 | 6.869 |
| CuPy | 122.847 | — | 4.290 | — |
| PyTorch SDPA | 12.443 | 221.398 | 0.054 | 0.218 |
| torch.compile | 12.494 | — | 0.105 | — |
| JAX jit | 22.253 | — | 3.452 | — |
| JAX jit (causal SDPA) | 22.339 | 1,975.495 | 0.504 | 2.132 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.725 | 14.340 | 0.399 | 0.363 |
| Parakeet (comprehension) | 13.413 | 16.169 | 0.352 | 0.295 |
| Parakeet (NumPy broadcast) | 13.405 | 17.072 | 0.259 | 0.295 |
| Parakeet (for loop) | 13.404 | 16.726 | 0.296 | 0.286 |
| CuPy | 26.330 | — | 0.752 | — |
| PyTorch (scatter_add) | 26.310 | 83.137 | 0.064 | 0.075 |
| torch.compile | 13.196 | — | 0.771 | — |
| JAX jit | 16.211 | — | 0.155 | — |
| JAX jit (segment sum) | 25.176 | 61.473 | 0.136 | 0.143 |
| Numba (parallel) | — | 17.198 | — | 2.462 |
| Numba (serial) | — | 44.482 | — | 0.416 |
| NumPy | — | 129.851 | — | 0.132 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.189 | 0.922 |
| Parakeet (pure BFS, multicore) | 14.659 | 1.000 |
| Parakeet (BFS->DFS, 1T) | 28.879 | 1.183 |
| Parakeet (BFS->DFS, multicore) | 14.939 | 1.225 |
| scikit-learn (HistGB) | 74.133 | 0.128 |
| LightGBM (1 tree) | 6.271 | 0.040 |
| XGBoost (hist, 1 tree) | 3.992 | 0.035 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.926 | 0.011 |
| Parakeet (pure BFS, multicore) | 7.366 | 0.009 |
| Parakeet (BFS->DFS, 1T) | 10.417 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 7.773 | 0.008 |
| scikit-learn (HistGB) | 61.732 | 0.127 |
| LightGBM (1 tree) | 7.564 | 0.029 |
| XGBoost (hist, 1 tree) | 3.791 | 0.039 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.575 | 8,097.075 | 1.288 | 8.415 |
| Parakeet (par.nn helpers) | 37.537 | 9,635.061 | 0.231 | 8.246 |
| Parakeet (par.* combinators) | 86.601 | 138,950.728 | 1.467 | 142.124 |
| CuPy | 74.787 | — | 0.549 | — |
| PyTorch (cross_entropy) | 20.900 | 780.965 | 0.022 | 0.840 |
| torch.compile | 11.790 | — | 1.476 | — |
| JAX jit | 15.412 | — | 4.867 | — |
| JAX jit (blocked logsumexp) | 21.365 | 1,710.050 | 1.151 | 1.899 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.960 | 34.566 | 0.627 | 0.151 | 0 | 0 | — |
| Parakeet functional FP32 | 5.194 | 37.042 | 13.286 | 10.276 | 9.3e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.712 | — | 9.456 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.552 | — | 12.246 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.536 | 17.221 | 14.124 | 24.421 | 6.7e-08 | 1e-07 | — |
| torch.compile TF32 | 2.539 | — | 4.968 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 2.660 | — | 8.313 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 2.521 | 31.683 | 37.228 | 1.644 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.873 | — | 12.610 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.004 | 28.895 | 9.181 | 0.749 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.706 | — | 4.910 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 49.897 | — | 10.427 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.813 | 184.478 | 0.029 | 0.510 | 0 | 0 | — |
| Parakeet functional FP32 | 24.712 | 297.314 | 24.168 | 26.454 | 2.5e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 9.802 | — | 19.202 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 11.396 | — | 24.341 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.396 | 145.622 | 15.614 | 18.504 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.305 | — | 12.393 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.332 | — | 11.702 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.613 | 275.451 | 50.838 | 1.310 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.440 | — | 17.014 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.513 | 262.234 | 15.537 | 1.216 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.294 | — | 6.748 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 324.588 | — | 26.678 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.924 | 967.800 | 0.074 | 1.973 | 0 | 0 | — |
| Parakeet functional FP32 | 108.133 | 1,426.525 | 48.171 | 53.615 | 2.4e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 30.727 | — | 40.530 | — | 8.2e-05 (4 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.463 | — | 49.152 | — | 8.1e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.592 | 740.227 | 25.139 | 32.056 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.902 | — | 22.362 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.742 | — | 0.030 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.320 | 1,096.945 | 48.771 | 2.603 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 17.731 | — | 19.260 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.210 | 1,146.596 | 17.347 | 2.274 | 1.8e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.898 | — | 8.000 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,748.695 | — | 52.090 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.11/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.310 | 0.659 |
| Parakeet TF32 PTX | 12.239 | 29.903 |
| Parakeet TF32 NVRTC | 9.455 | 28.203 |
| Parakeet TF32 nvcc | 9.684 | 28.119 |
| torch.compile FP32 | 8.282 | 14.349 |
| torch.compile TF32 | 4.153 | 8.343 |
| torch.compile SDPA TF32 | 4.252 | 7.909 |
| JAX jit FP32 | 12.024 | 51.033 |
| JAX jit TF32 | 6.699 | 16.332 |
| JAX tuned (QKV + SDPA) FP32 | 10.426 | 15.174 |
| JAX tuned (QKV + SDPA) TF32 | 5.233 | 6.646 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 34.563 | 1,327.134 | 0.411 | 3.079 |
| Parakeet (2D comprehension) | 24.810 | 1,031.099 | 0.283 | 1.319 |
| PyTorch (CUDA eager) | 301.774 | — | 0.375 | — |
| PyTorch (CUDA torch.compile) | 16.247 | — | 78.176 | — |
| JAX (CUDA jit) | 26.623 | — | 4.470 | — |
| Numba (parallel) | — | 1,049.388 | — | 1.972 |
| PyTorch (shifted stencil) | — | 16,721.463 | — | 16.362 |
| JAX (jit shifted stencil) | — | 2,408.790 | — | 3.022 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 46.335 | 789.471 | 1.607 | 1.300 |
| Parakeet (online parfor, O(N) mem) | 1,173.665 | 1,194.305 | 1.446 | 1.429 |
| PyTorch (CUDA eager) | 46.413 | — | 0.245 | — |
| PyTorch (CUDA torch.compile) | 15.979 | — | 19.117 | — |
| JAX (CUDA jit) | 12.290 | — | 4.042 | — |
| SciPy (cdist + logsumexp) | — | 22,858.440 | — | 23.534 |
| Numba (parallel online) | — | 1,252.887 | — | 3.304 |
| PyTorch (cdist + logsumexp) | — | 2,857.410 | — | 2.775 |
| JAX (jit + logsumexp) | — | 1,295.676 | — | 1.766 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.769 | 637.739 | 0.234 | 0.852 |
| Parakeet (NumPy vectorized) | 9.569 | 633.054 | 0.422 | 1.075 |
| PyTorch (CUDA eager) | 871.300 | — | 0.872 | — |
| JAX (CUDA jit) | 34.577 | — | 0.163 | — |
| NumPy (vectorized RK4) | — | 30,740.383 | — | 43.699 |
| Numba (parallel) | — | 611.417 | — | 1.222 |
| PyTorch (vectorized RK4) | — | 2,416.081 | — | 3.229 |
| JAX (jit + fori_loop) | — | 4,955.752 | — | 4.800 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 966.066 | 1,121.115 | 1.171 | 1.347 |
| Parakeet (par.value_and_grad) | 73.378 | 3,308.587 | 0.681 | 3.660 |
| Parakeet (closed-form grad) | 71.434 | 3,181.753 | 0.680 | 3.312 |
| PyTorch (CUDA autograd) | 35.161 | — | 0.090 | — |
| JAX (CUDA jit + value_and_grad) | 31.357 | — | 0.354 | — |
| NumPy (vectorized GD) | — | 2,553.733 | — | 2.664 |
| Numba (parallel) | — | 1,119.789 | — | 2.537 |
| PyTorch (autograd GD) | — | 6,584.338 | — | 7.122 |
| JAX (jit + value_and_grad) | — | 5,229.587 | — | 4.987 |
| scikit-learn (L-BFGS solver) | — | 722.499 | — | 0.725 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.195 | 21.944 | 0.287 | 0.664 |
| JAX (sorted segment sum) | 6.687 | — | 0.146 | — |
| Parakeet (comprehension) | — | 21.415 | — | 0.329 |
| Parakeet (loop, 1T) | — | 21.537 | — | 0.333 |
| SciPy (scipy.sparse CSR) | — | 57.051 | — | 0.063 |
| Numba (parallel) | — | 34.953 | — | 1.155 |
| PyTorch (sparse CSR mm) | — | 22.839 | — | 0.063 |
| JAX (jit segment_sum) | — | 166.490 | — | 0.409 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.488 | 1.869 | 0.300 | 0.271 |
| JAX (batched anti-diagonals) | 3.772 | — | 0.123 | — |
| Parakeet (loop, 1T) | — | 28.426 | — | 0.240 |
| Numba (parallel) | — | 2.763 | — | 1.095 |
| NumPy (anti-diagonal batched) | — | 1,034.259 | — | 1.038 |
| PyTorch (anti-diagonal batched) | — | 165.449 | — | 0.184 |
| JAX (vmap + lax.scan) | — | 60.056 | — | 0.440 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.248 | 2.638 | 0.345 | 0.292 |
| JAX (jit + lax.scan) | 3.542 | 36.042 | 0.121 | 0.242 |
| NumPy (batched vectorized) | — | 365.123 | — | 0.380 |
| Numba (parallel) | — | 3.208 | — | 1.677 |
| PyTorch (batched vectorized) | — | 64.692 | — | 0.099 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.249 | 19.793 | 0.312 | 2.877 |
| Parakeet (par.map) | 0.240 | — | 0.244 | — |
| Parakeet (comprehension) | 0.249 | 20.503 | 0.240 | 0.223 |
| PyTorch (torch.compile) | 0.126 | — | 2.156 | — |
| PyTorch (eager) | 0.657 | — | 0.051 | — |
| JAX (jit) | 0.275 | — | 0.139 | — |
| Parakeet (par operators) | — | 19.279 | — | 0.240 |
| Parakeet (loop, 1T) | — | 21.330 | — | 0.238 |
| NumPy (broadcast) | — | 186.583 | — | 0.201 |
| Numba (parallel) | — | 4.790 | — | 1.859 |
| Numba (1T) | — | 89.541 | — | 0.363 |
| PyTorch (CPU) | — | 50.304 | — | 0.143 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.191 | — | 0.211 | — |
| Parakeet (comprehension) | 0.202 | 4.121 | 0.223 | 0.229 |
| JAX (jit) | 4.213 | — | 0.093 | — |
| Parakeet (par operators) | — | 3.829 | — | 0.254 |
| Parakeet (loop, 1T) | — | 94.504 | — | 0.292 |
| NumPy (vectorized) | — | 1,492.130 | — | 1.365 |
| Numba (parallel) | — | 7.290 | — | 0.690 |
| Numba (1T) | — | 84.892 | — | 0.304 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.099 | — | 0.217 | — |
| Parakeet (NumPy) | 2.352 | 23.092 | 1.602 | 0.627 |
| Parakeet (comprehension) | 9.008 | 4.076 | 1.625 | 0.282 |
| PyTorch (torch.compile) | 0.404 | — | 0.949 | — |
| JAX (jit) | 0.402 | — | 1.559 | — |
| Parakeet (par operators) | — | 2.893 | — | 0.233 |
| Parakeet (loop, 1T) | — | 60.733 | — | 0.317 |
| NumPy (broadcast) | — | 1,077.029 | — | 1.037 |
| Numba (parallel) | — | 3.969 | — | 0.593 |
| PyTorch (broadcast) | — | 124.319 | — | 0.104 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.928 | 18.132 | 0.412 | 0.420 |
| Parakeet (par.parfor) | 24.165 | — | 0.275 | — |
| Parakeet (comprehension) | 0.714 | 22.450 | 0.280 | 0.380 |
| PyTorch (torch.compile) | 0.275 | — | 2.727 | — |
| JAX (jit) | 2.128 | — | 0.060 | — |
| Parakeet (par operators) | — | 11.286 | — | 0.341 |
| Parakeet (loop, 1T) | — | 61.257 | — | 0.348 |
| NumPy (slicing) | — | 32.803 | — | 0.030 |
| Numba (parallel) | — | 11.014 | — | 0.610 |
| PyTorch (conv2d) | — | 60.825 | — | 0.124 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.522 | — | 0.232 | — |
| JAX (associative_scan) | 0.815 | — | 1.306 | — |
| Parakeet (parallel scan) | — | 20.141 | — | 0.274 |
| Parakeet (SciPy lfilter) | — | 3.041 | — | 0.263 |
| Parakeet (1T) | — | 31.957 | — | 0.241 |
| SciPy (lfilter) | — | 62.365 | — | 0.063 |
| Numba (1T) | — | 20.789 | — | 0.167 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.127 | 14.292 | 0.684 | 0.574 |
| Parakeet (comprehension) | 4.129 | 16.633 | 0.596 | 0.578 |
| PyTorch (torch.compile) | 0.357 | — | 1.452 | — |
| JAX (jit) | 0.829 | — | 0.406 | — |
| Parakeet (loop, 1T) | — | 321.426 | — | 0.886 |
| NumPy (matmul + add.at) | — | 139.498 | — | 0.153 |
| Numba (parallel) | — | 15.334 | — | 3.380 |
| PyTorch (cdist + scatter) | — | 23.294 | — | 0.084 |
| scikit-learn (KMeans, 1 iter) | — | 68.528 | — | 0.126 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.823 | — | 0.749 |
| Parakeet (Myers, 1T) | — | 5.737 | — | 0.259 |
| Parakeet (naive DP, multicore) | — | 4.917 | — | 0.302 |
| edlib (C++ Myers) | — | 8.473 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.535 | — | 0.005 |
| Numba (parallel) | — | 0.819 | — | 2.658 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.662 | — | 1.236 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 2.180 | — |
| Parakeet (tiled, multicore) | — | 32.654 | — | 1.921 |
| Parakeet (tiled, 1T) | — | 56.304 | — | 0.471 |
| Parakeet (naive loop, 1T) | — | 70.741 | — | 0.281 |
| RDKit (C++ BulkTanimoto) | — | 313.198 | — | 0.309 |
| Numba (parallel) | — | 3.546 | — | 0.846 |
| SciPy (cdist jaccard) | — | 8,032.313 | — | 8.051 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.768 | 8.911 | 0.670 | 0.058 |
| Parakeet (par.map, multicore) | — | 1.531 | — | 5.796 |
| Parakeet (comprehension, multicore) | — | 1.593 | — | 4.570 |
| Parakeet (naive loop, 1T) | — | 17.470 | — | 2.967 |
| NumPy (batched SVD) | — | 27.794 | — | 0.037 |
| Biotite (batched f32) | — | 29.580 | — | 0.032 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 16.433 | — | 0.405 | — |
| PyTorch (scatter_add) | 0.832 | — | 0.027 | — |
| Parakeet (scatter, multicore) | — | 28.731 | — | 0.412 |
| Parakeet (scatter, 1T) | — | 29.836 | — | 0.278 |
| Parakeet (naive loop, 1T) | — | 22.596 | — | 0.293 |
| NumPy (6× bincount) | — | 35.537 | — | 0.044 |
| Numba (1T) | — | 8.788 | — | 0.264 |
| Numba (parallel) | — | 76.233 | — | 3.994 |
| PyTorch (scatter) | — | 17.310 | — | 0.038 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.217 | 1.444 | 0.537 | 0.414 |
| Parakeet (par.parfor) | 0.200 | 1.499 | 0.338 | 0.346 |
| Parakeet (NumPy) | 0.446 | 6.995 | 2.585 | 2.655 |
| PyTorch (torch.compile) | 0.080 | — | 1.904 | — |
| JAX (jit) | 0.276 | — | 0.337 | — |
| Parakeet (loop, 1T) | — | 11.451 | — | 0.308 |
| NumPy (broadcast) | — | 34.797 | — | 0.045 |
| Biotite (dihedral) | — | 44.040 | — | 0.045 |
| Numba (parallel) | — | 1.421 | — | 1.004 |
| PyTorch (vectorized) | — | 11.732 | — | 0.015 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.659 | — | 0.391 | — |
| Parakeet (filter_pairs) | 1.992 | — | 0.323 | — |
| PyTorch (cdist + nonzero) | 0.840 | — | 0.033 | — |
| Parakeet (cell list, multicore) | — | 1.774 | — | 0.860 |
| Parakeet (filtered comprehension) | — | 2.115 | — | 0.331 |
| Parakeet (par.filter_pairs) | — | 3.060 | — | 0.304 |
| Parakeet (loop, 1T) | — | 16.829 | — | 0.297 |
| SciPy (cKDTree.query_pairs) | — | 6.009 | — | 0.007 |
| Biotite (CellList) | — | 8.973 | — | 0.011 |
| Numba (parallel O(N^2)) | — | 5.453 | — | 1.470 |
| SciPy (cdist full matrix) | — | 108.804 | — | 0.109 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.374 | 0.385 |
| Parakeet (traceback, multicore) | 1.455 | 0.631 |
| Parakeet (traceback, 1T) | 14.866 | 0.570 |
| Biopython (C PairwiseAligner) | 15.475 | 0.017 |
| Biotite (Cython align_optimal) | 24.039 | 0.026 |
| parasail (C SIMD) | 14.057 | 0.013 |
| Numba (parallel) | 1.382 | 1.858 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.561 | 0.647 |
| Parakeet (c, 1T) | 10.277 | 0.582 |
| minimap2 (mappy, multithreaded) | 99.722 | 0.103 |
| minimap2 (mappy, 1T) | 1,377.102 | 1.629 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 180.639 | 0.628 |
| Parakeet (read comprehension) | 179.687 | 0.734 |
| Parakeet (rolling loop, 1T) | 245.411 | 0.682 |
| Numba (parallel rolling) | 560.494 | 4.425 |
| Biotite (KmerAlphabet) | 5,613.052 | 10.726 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.994 | 0.799 |
| Parakeet (k-mer + EM, multicore) | 136.079 | 0.721 |
| Parakeet (rolling EC + EM, 1T) | 79.338 | 0.772 |
| salmon quant (C++ CLI, multithreaded) | 995.320 | 1.014 |
| minimap2 (mappy, multithreaded) + EM | 4,004.268 | 3.850 |
| Numba (parallel EC + EM) | 77.004 | 5.288 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.610 | 1.792 |
| Parakeet (1T) | 25.766 | 0.029 |
| Numba (parallel, 32T) | 16.715 | 13.822 |
| isovar (openvax Python) | 16,040.448 | 16.544 |
| Python (pure reference) | 2,559.175 | 2.553 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 2.004 | 0.657 |
| Parakeet (pandas, dense keys) | 4.629 | 1.047 |
| Parakeet (SeriesGroupBy .agg) | 4.425 | 0.752 |
| Parakeet (pandas, dynamic keys) | 74.585 | 1.038 |
| Parakeet (direct pd.DataFrame) | 77.762 | 0.083 |
| pandas (eager) | 28.040 | 0.041 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 75.362 | 0.891 |
| Parakeet (direct pd.DataFrame) | 68.080 | 0.054 |
| pandas (eager) | 15.473 | 0.023 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 18.916 | 1.111 |
| Parakeet (direct pd.DataFrame) | 25.713 | 0.031 |
| pandas (eager) | 8.794 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.722 | 0.386 |
| Parakeet (direct pd.DataFrame) | 8.535 | 0.009 |
| pandas (eager) | 5.403 | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.631 | 0.629 |
| Parakeet (direct pd.Series) | 5.470 | 0.006 |
| pandas (eager) | 21.613 | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 7.291 | 0.587 |
| Parakeet (direct pd.Series) | 10.001 | 0.010 |
| pandas (eager) | 27.347 | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.993 | 0.483 |
| pandas (eager, object str) | 18.623 | 0.031 |
| Parakeet (direct pd.Series Arrow) | 2.165 | 0.002 |
| pandas (eager, pyarrow str) | 18.475 | 0.026 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 12.060 | 0.701 |
| Parakeet (direct pd.Series Float64) | 13.349 | 0.012 |
| pandas (eager) | 28.025 | 0.034 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.658 | 0.435 |
| Parakeet (direct pd.DataFrame) | 9.409 | 0.011 |
| pandas (eager) | 28.147 | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.588 | 0.242 |
| Python class + NumPy (eager) | 1.534 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.446 | 0.208 |
| Parakeet (Alphabet LUT) | 1.212 | 0.202 |
| Parakeet (loop, 1T) | 2.754 | 0.184 |
| NumPy (broadcast) | 20.252 | 0.019 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.663 | 0.618 |
| Parakeet (comprehension) | 0.509 | 0.397 |
| Parakeet (par.* combinators) | 0.521 | 0.389 |
| Parakeet (par.map) | 0.563 | 0.378 |
| Parakeet (for loop) | 0.474 | 0.381 |
| Numba (parallel) | 0.332 | 1.114 |
| Faiss (IndexFlatL2) | 0.068 | 0.003 |
| SciPy (cKDTree) | 8.552 | 0.010 |
| scikit-learn (brute) | 1.142 | 0.022 |
| PyKeOps | 0.103 | 4.940 |
| PyTorch (cdist) | 0.375 | 0.018 |
| NumPy | 16.198 | 0.019 |
| JAX jit (blocked GEMM) | 0.575 | 0.220 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.138 | 0.459 |
| Parakeet (par.nn helpers) | 1.271 | 0.316 |
| Parakeet (comprehension) | 0.852 | 0.287 |
| Parakeet (par.* combinators) | 1.203 | 0.302 |
| Parakeet (for loop) | 3.155 | 0.307 |
| Numba (parallel) | 0.732 | 1.776 |
| PyKeOps | 0.204 | 4.755 |
| SciPy (cdist) | 1.518 | 0.008 |
| PyTorch (cdist) | 0.639 | 0.006 |
| NumPy | 16.066 | 0.017 |
| JAX jit (blocked GEMM) | 2.360 | 0.094 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.499 | 0.002 |
| Parakeet (comprehension) | 1.477 | 0.001 |
| Parakeet (par.* combinators) | 1.504 | 0.002 |
| Parakeet (par.map) | 1.423 | 0.001 |
| Parakeet (for loop) | 1.395 | 0.001 |
| Numba (parallel) | 4.506 | 0.004 |
| Faiss (IndexFlatL2) | 0.965 | 0.002 |
| SciPy (cKDTree) | 12.017 | 0.018 |
| scikit-learn (brute) | 18.024 | 0.018 |
| PyKeOps | 2.171 | 0.005 |
| PyTorch (cdist) | 1.348 | 0.017 |
| NumPy | 307.881 | 0.307 |
| JAX jit (blocked GEMM) | 4.832 | 0.092 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.390 | 0.005 |
| Parakeet (par.nn helpers) | 4.254 | 0.004 |
| Parakeet (comprehension) | 3.180 | 0.003 |
| Parakeet (par.* combinators) | 4.282 | 0.004 |
| Parakeet (for loop) | 18.878 | 0.017 |
| Numba (parallel) | 6.155 | 0.007 |
| PyKeOps | 4.251 | 0.007 |
| SciPy (cdist) | 81.992 | 0.082 |
| PyTorch (cdist) | 22.476 | 0.070 |
| NumPy | 348.109 | 0.350 |
| JAX jit (blocked GEMM) | 10.853 | 0.130 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.062 | 0.305 |
| Parakeet (par.nn helpers) | 2.097 | 0.315 |
| Parakeet (par.* combinators) | 10.390 | 0.963 |
| PyTorch SDPA | 0.367 | 0.004 |
| NumPy | 7.427 | 0.017 |
| JAX jit (causal SDPA) | 3.443 | 0.103 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.980 | 0.289 |
| Parakeet (par.nn helpers) | 2.019 | 0.294 |
| Parakeet (par.* combinators) | 42.541 | 0.294 |
| PyTorch (cross_entropy) | 0.525 | 0.004 |
| NumPy | 3.736 | 0.007 |
| JAX jit (blocked logsumexp) | 3.836 | 0.169 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.651 | 0.290 |
| Parakeet (comprehension) | 0.638 | 0.284 |
| Parakeet (NumPy broadcast) | 0.566 | 0.277 |
| Parakeet (for loop) | 0.620 | 0.280 |
| Numba (parallel) | 0.654 | 2.468 |
| Numba (serial) | 0.260 | 0.385 |
| PyTorch (scatter_add) | 0.457 | 0.001 |
| NumPy | 0.700 | 0.001 |
| JAX jit (segment sum) | 0.732 | 0.091 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.11 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`779131dae45a`](https://github.com/iskandr/parakeet/commit/779131dae45a6670ee2a5ce31daf79e1ab4c12cb).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-FagSEVtfu8Ut9co5EDqxPN) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-2ynhg6Sk0YuK8iGhMkWaSj) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-bA6tTI3UXfmxrfx9cq9KXF) · [index_networks](https://modal.com/apps/iskandr/main/ap-wE1j9ZtfvHsl4X1WxDWwya) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-Uq5DL4EphTPGz4JQ1nFm1y) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-ySOwwbpcbceNEbTTcCrv2f) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-3znZ80nUe9pgU0E1CSGJjB) · [torch_interop](https://modal.com/apps/iskandr/main/ap-ZVdVWfoSNUYoKXSwMA9j1j) · [nanogpt](https://modal.com/apps/iskandr/main/ap-HgGfb2dt3cwVgpjmkL1Rfz) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-kkzDqsOWgZ2Hi39QZiE54r)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-4GTHGJhuYxklng2CyS7UjA) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-LXy72AqxiBZGCfzSNSnAOY) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-LeLLTkzsonDA7tnv3BihvI) · [index_networks](https://modal.com/apps/iskandr/main/ap-ENJqBQUhT1YmMGpsmqbkqV) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-LfvjVuGurcawAIBOga7XA7) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-z2ZvvKXiTyKh3LAOrWorEw) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-QVzr3TtlkY3UX8xauNR0jM) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-dFVcKQEdEkrFCswG0RZZ2F) · [torch_interop](https://modal.com/apps/iskandr/main/ap-71C0Em1mmADuDcJ2cn8ccm) · [nanogpt](https://modal.com/apps/iskandr/main/ap-hSPPSNbklttpPEFDsr3b8M) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-9PCezm8WOZgKEaMYpM0Zwm)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.11/benchmarks)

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
| Parakeet (planned) | 0.224 | 0.625 | 0.751 | 0.530 |
| Parakeet (source order) | 213.675 | 9.518 | 1.167 | 0.220 |
| JAX jit (factored) | 0.287 | 0.604 | 0.245 | 0.181 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.201 | 0.749 | 0.459 | 0.203 |
| Parakeet (source order) | 0.841 | 0.447 | 0.370 | 0.180 |
| JAX jit (factored) | 0.326 | 0.244 | 0.227 | 0.084 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.189 | 0.351 | 0.505 | 0.223 |
| Parakeet (source order) | 0.889 | 0.914 | 0.401 | 0.196 |
| JAX jit (factored) | 0.278 | 0.446 | 0.161 | 0.066 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.317 | 3.128 | 0.582 | 0.621 |
| JAX jit (sorted segment reductions) | 0.409 | 5.609 | 0.298 | 0.468 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.764 | 1.620 | 0.458 | 0.526 |
| JAX jit (rolling hyperplanes) | 3.708 | 3.475 | 0.226 | 0.408 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.803 | 1.411 | 0.335 | 0.547 |
| Parakeet (Arrow input) | 4.835 | 5.554 | 0.249 | 0.221 |
| pandas Categorical | — | 0.046 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.185 | 1.020 | 0.200 | 0.190 |
| JAX jit (static dictionary) | 0.143 | 0.358 | 0.076 | 0.117 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.313 | 1.085 | 0.443 | 0.532 |
| JAX jit (packed gather) | 0.264 | 0.935 | 0.154 | 0.216 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.577 | 14.614 | 0.004 | 0.593 |
| PyTorch eager | 0.396 | 0.862 | 0.001 | 0.003 |
| torch.compile | 0.416 | 0.483 | 1.211 | 2.543 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.752 | 1.290 | 1.742 | 0.566 |
| PyTorch eager | 0.068 | 0.313 | 0.141 | 0.032 |
| torch.compile | 0.125 | 0.305 | 5.020 | 17.508 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

<!-- end measurements -->
