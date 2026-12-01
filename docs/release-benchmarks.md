# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.10 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.10) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.381 | 493.189 | 0.770 | 1.463 |
| Parakeet (comprehension) | 30.365 | 483.476 | 0.647 | 0.938 |
| Parakeet (par.* combinators) | 32.573 | 481.297 | 0.627 | 0.946 |
| Parakeet (par.map) | 30.370 | 440.892 | 0.257 | 0.915 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.190 | — | 0.257 | — |
| torch.compile | 19.541 | — | 7.267 | — |
| torch.compile (broadcast) | 79.902 | — | 7.111 | — |
| JAX jit | 131.101 | — | 0.375 | — |
| JAX jit (blocked GEMM) | 25.132 | 732.456 | 2.139 | 1.314 |
| Faiss (IndexFlatL2) | 17.889 | 852.243 | 0.118 | 0.927 |
| PyKeOps | 42.915 | 1,199.322 | 0.164 | 7.008 |
| Numba (parallel) | — | 1,633.048 | — | 3.204 |
| SciPy (cKDTree) | — | 2,835.182 | — | 2.949 |
| scikit-learn (brute) | — | 10,202.307 | — | 10.456 |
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
| Parakeet (NumPy style) · untiled | 6.506 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.199 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.514 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.218 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.378 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.251 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.394 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.264 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.009 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.486 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.036 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.501 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.335 | 1,865.033 | 2.020 | 2.360 |
| Parakeet (par.nn helpers) | 68.373 | 1,989.356 | 0.356 | 2.184 |
| Parakeet (comprehension) | 68.074 | 1,369.164 | 1.000 | 1.761 |
| Parakeet (par.* combinators) | 68.358 | 1,882.242 | 0.374 | 2.189 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.848 | — | 0.095 | — |
| torch.compile | 37.559 | — | 4.297 | — |
| torch.compile (broadcast) | 98.404 | — | 3.428 | — |
| JAX jit | 150.735 | — | 6.504 | — |
| JAX jit (blocked GEMM) | 50.873 | 4,989.193 | 1.611 | 5.713 |
| PyKeOps | 46.846 | 2,333.452 | 0.141 | 7.682 |
| Numba (parallel) | — | 2,318.959 | — | 4.202 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.018 | 2,920.704 | 2.382 | 3.136 |
| Parakeet (par.nn helpers) | 27.967 | 2,807.699 | 0.382 | 3.276 |
| Parakeet (par.* combinators) | 46.556 | 5,852.011 | 2.786 | 6.780 |
| CuPy | 126.075 | — | 5.370 | — |
| PyTorch SDPA | 14.302 | 166.749 | 0.072 | 0.191 |
| torch.compile | 14.271 | — | 0.145 | — |
| JAX jit | 24.023 | — | 3.587 | — |
| JAX jit (causal SDPA) | 23.901 | 1,955.772 | 0.563 | 1.949 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.506 | 17.404 | 0.477 | 0.289 |
| Parakeet (comprehension) | 13.500 | 23.986 | 0.432 | 0.302 |
| Parakeet (NumPy broadcast) | 13.488 | 25.162 | 0.309 | 0.298 |
| Parakeet (for loop) | 13.504 | 28.092 | 0.357 | 0.303 |
| CuPy | 26.362 | — | 0.976 | — |
| PyTorch (scatter_add) | 26.352 | 78.841 | 0.081 | 0.082 |
| torch.compile | 13.252 | — | 1.083 | — |
| JAX jit | 13.370 | — | 0.207 | — |
| JAX jit (segment sum) | 25.601 | 63.119 | 0.183 | 0.163 |
| Numba (parallel) | — | 29.661 | — | 2.308 |
| Numba (serial) | — | 52.366 | — | 0.415 |
| NumPy | — | 138.902 | — | 0.142 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.717 | 0.866 |
| Parakeet (pure BFS, multicore) | 11.271 | 0.916 |
| Parakeet (BFS->DFS, 1T) | 25.747 | 1.048 |
| Parakeet (BFS->DFS, multicore) | 11.877 | 1.087 |
| scikit-learn (HistGB) | 65.992 | 0.115 |
| LightGBM (1 tree) | 3.975 | 0.034 |
| XGBoost (hist, 1 tree) | 3.349 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.646 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.634 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 10.119 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 5.945 | 0.007 |
| scikit-learn (HistGB) | 52.132 | 0.055 |
| LightGBM (1 tree) | 6.490 | 0.024 |
| XGBoost (hist, 1 tree) | 3.605 | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.127 | 7,656.133 | 1.773 | 6.115 |
| Parakeet (par.nn helpers) | 38.160 | 8,367.605 | 0.276 | 7.228 |
| Parakeet (par.* combinators) | 89.188 | 112,161.743 | 1.750 | 111.735 |
| CuPy | 77.684 | — | 0.705 | — |
| PyTorch (cross_entropy) | 20.913 | 723.697 | 0.021 | 0.785 |
| torch.compile | 13.978 | — | 2.018 | — |
| JAX jit | 16.644 | — | 4.952 | — |
| JAX jit (blocked logsumexp) | 23.315 | 1,446.839 | 1.445 | 1.644 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.683 | 39.883 | 0.490 | 0.144 | 0 | 0 | — |
| Parakeet functional FP32 | 4.522 | 38.855 | 11.435 | 11.396 | 7.5e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.550 | — | 8.199 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.326 | — | 10.570 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.302 | 13.860 | 11.873 | 25.404 | 3.4e-08 | 1e-07 | — |
| torch.compile TF32 | 2.285 | — | 4.149 | — | 7.4e-05 | — | — |
| torch.compile SDPA TF32 | 2.366 | — | 7.402 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 1.994 | 32.294 | 35.492 | 1.489 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.504 | — | 11.958 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.497 | 34.191 | 9.095 | 0.750 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.112 | — | 4.560 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 45.607 | — | 11.124 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.614 | 208.202 | 0.020 | 0.564 | 0 | 0 | — |
| Parakeet functional FP32 | 24.843 | 317.429 | 19.397 | 27.254 | 2.1e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.600 | — | 15.730 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 9.968 | — | 21.279 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.365 | 159.064 | 13.261 | 20.114 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.812 | — | 10.410 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.963 | — | 10.006 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.159 | 346.543 | 49.897 | 1.689 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.603 | — | 15.949 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.138 | 299.574 | 14.253 | 1.279 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 3.835 | — | 6.471 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 318.526 | — | 27.496 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.189 | 1,194.589 | 0.062 | 1.984 | 0 | 0 | — |
| Parakeet functional FP32 | 106.841 | 1,769.410 | 40.166 | 59.005 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.086 | — | 34.011 | — | 8.1e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.749 | — | 44.091 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.873 | 696.436 | 20.889 | 32.376 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.327 | — | 18.351 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.869 | — | 0.028 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.227 | 1,156.488 | 44.242 | 2.429 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.388 | — | 18.501 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.179 | 1,165.199 | 15.560 | 2.328 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.773 | — | 7.428 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,664.981 | — | 57.077 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.10/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.819 | 0.661 |
| Parakeet TF32 PTX | 12.150 | 30.843 |
| Parakeet TF32 NVRTC | 9.457 | 27.659 |
| Parakeet TF32 nvcc | 9.551 | 27.886 |
| torch.compile FP32 | 8.345 | 14.283 |
| torch.compile TF32 | 4.140 | 8.259 |
| torch.compile SDPA TF32 | 4.249 | 7.845 |
| JAX jit FP32 | 12.527 | 51.225 |
| JAX jit TF32 | 6.168 | 16.453 |
| JAX tuned (QKV + SDPA) FP32 | 10.408 | 15.223 |
| JAX tuned (QKV + SDPA) TF32 | 5.264 | 6.734 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.546 | 1,166.821 | 0.391 | 2.489 |
| Parakeet (2D comprehension) | 24.849 | 864.480 | 0.285 | 1.107 |
| PyTorch (CUDA eager) | 301.834 | — | 0.374 | — |
| PyTorch (CUDA torch.compile) | 16.234 | — | 78.572 | — |
| JAX (CUDA jit) | 19.336 | — | 4.593 | — |
| Numba (parallel) | — | 969.412 | — | 1.753 |
| PyTorch (shifted stencil) | — | 12,860.072 | — | 12.402 |
| JAX (jit shifted stencil) | — | 1,544.537 | — | 2.195 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 48.216 | 646.560 | 1.754 | 1.032 |
| Parakeet (online parfor, O(N) mem) | 1,173.243 | 903.559 | 1.451 | 1.140 |
| PyTorch (CUDA eager) | 46.631 | — | 0.272 | — |
| PyTorch (CUDA torch.compile) | 16.045 | — | 18.603 | — |
| JAX (CUDA jit) | 12.308 | — | 4.022 | — |
| SciPy (cdist + logsumexp) | — | 13,234.481 | — | 12.987 |
| Numba (parallel online) | — | 1,155.850 | — | 3.279 |
| PyTorch (cdist + logsumexp) | — | 2,405.044 | — | 2.681 |
| JAX (jit + logsumexp) | — | 927.765 | — | 1.022 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.843 | 619.302 | 0.236 | 0.831 |
| Parakeet (NumPy vectorized) | 9.936 | 585.840 | 0.424 | 1.090 |
| PyTorch (CUDA eager) | 874.052 | — | 0.874 | — |
| JAX (CUDA jit) | 34.568 | — | 0.164 | — |
| NumPy (vectorized RK4) | — | 42,027.016 | — | 38.518 |
| Numba (parallel) | — | 609.070 | — | 1.159 |
| PyTorch (vectorized RK4) | — | 8,498.091 | — | 8.230 |
| JAX (jit + fori_loop) | — | 4,670.443 | — | 5.063 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,017.245 | 181.813 | 1.177 | 0.424 |
| Parakeet (par.value_and_grad) | 77.080 | 918.966 | 0.693 | 1.313 |
| Parakeet (closed-form grad) | 71.520 | 872.135 | 0.685 | 1.281 |
| PyTorch (CUDA autograd) | 35.540 | — | 0.110 | — |
| JAX (CUDA jit + value_and_grad) | 31.305 | — | 0.361 | — |
| NumPy (vectorized GD) | — | 571.185 | — | 0.550 |
| Numba (parallel) | — | 265.687 | — | 1.524 |
| PyTorch (autograd GD) | — | 5,355.522 | — | 4.537 |
| JAX (jit + value_and_grad) | — | 3,801.753 | — | 3.603 |
| scikit-learn (L-BFGS solver) | — | 290.503 | — | 0.301 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.244 | 38.800 | 0.287 | 0.537 |
| JAX (sorted segment sum) | 6.605 | — | 0.155 | — |
| Parakeet (comprehension) | — | 51.287 | — | 0.298 |
| Parakeet (loop, 1T) | — | 35.227 | — | 0.415 |
| SciPy (scipy.sparse CSR) | — | 42.730 | — | 0.048 |
| Numba (parallel) | — | 29.284 | — | 1.668 |
| PyTorch (sparse CSR mm) | — | 19.377 | — | 0.057 |
| JAX (jit segment_sum) | — | 150.203 | — | 0.380 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.511 | 2.104 | 0.325 | 0.226 |
| JAX (batched anti-diagonals) | 3.734 | — | 0.133 | — |
| Parakeet (loop, 1T) | — | 29.937 | — | 0.232 |
| Numba (parallel) | — | 3.078 | — | 0.915 |
| NumPy (anti-diagonal batched) | — | 1,137.088 | — | 1.134 |
| PyTorch (anti-diagonal batched) | — | 266.586 | — | 0.280 |
| JAX (vmap + lax.scan) | — | 49.420 | — | 0.417 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.250 | 3.424 | 0.351 | 0.588 |
| JAX (jit + lax.scan) | 3.006 | 64.516 | 0.125 | 0.288 |
| NumPy (batched vectorized) | — | 424.434 | — | 0.452 |
| Numba (parallel) | — | 3.918 | — | 1.864 |
| PyTorch (batched vectorized) | — | 112.089 | — | 0.142 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.240 | 23.528 | 0.310 | 2.528 |
| Parakeet (par.map) | 0.248 | — | 0.240 | — |
| Parakeet (comprehension) | 0.237 | 31.797 | 0.233 | 0.248 |
| PyTorch (torch.compile) | 0.127 | — | 2.611 | — |
| PyTorch (eager) | 0.659 | — | 0.051 | — |
| JAX (jit) | 0.281 | — | 0.166 | — |
| Parakeet (par operators) | — | 18.775 | — | 0.257 |
| Parakeet (loop, 1T) | — | 17.761 | — | 0.236 |
| NumPy (broadcast) | — | 165.265 | — | 0.194 |
| Numba (parallel) | — | 3.925 | — | 1.249 |
| Numba (1T) | — | 86.950 | — | 0.344 |
| PyTorch (CPU) | — | 39.549 | — | 0.117 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.194 | — | 0.227 | — |
| Parakeet (comprehension) | 0.194 | 3.675 | 0.247 | 0.204 |
| JAX (jit) | 4.249 | — | 0.101 | — |
| Parakeet (par operators) | — | 3.807 | — | 0.209 |
| Parakeet (loop, 1T) | — | 89.400 | — | 0.277 |
| NumPy (vectorized) | — | 1,194.594 | — | 1.166 |
| Numba (parallel) | — | 7.075 | — | 0.628 |
| Numba (1T) | — | 84.729 | — | 0.297 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.105 | — | 0.231 | — |
| Parakeet (NumPy) | 2.361 | 21.105 | 1.581 | 0.567 |
| Parakeet (comprehension) | 9.144 | 4.186 | 1.623 | 0.279 |
| PyTorch (torch.compile) | 0.395 | — | 1.010 | — |
| JAX (jit) | 0.411 | — | 1.586 | — |
| Parakeet (par operators) | — | 3.089 | — | 0.227 |
| Parakeet (loop, 1T) | — | 59.799 | — | 0.306 |
| NumPy (broadcast) | — | 1,006.497 | — | 1.016 |
| Numba (parallel) | — | 3.708 | — | 0.553 |
| PyTorch (broadcast) | — | 97.537 | — | 0.086 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.947 | 17.244 | 0.427 | 0.444 |
| Parakeet (par.parfor) | 24.328 | — | 0.289 | — |
| Parakeet (comprehension) | 0.713 | 16.585 | 0.284 | 0.354 |
| PyTorch (torch.compile) | 0.279 | — | 2.699 | — |
| JAX (jit) | 2.103 | — | 0.065 | — |
| Parakeet (par operators) | — | 9.116 | — | 0.333 |
| Parakeet (loop, 1T) | — | 59.606 | — | 0.339 |
| NumPy (slicing) | — | 47.036 | — | 0.036 |
| Numba (parallel) | — | 10.415 | — | 0.746 |
| PyTorch (conv2d) | — | 69.136 | — | 0.117 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.574 | — | 0.238 | — |
| JAX (associative_scan) | 0.817 | — | 1.266 | — |
| Parakeet (parallel scan) | — | 14.955 | — | 0.280 |
| Parakeet (SciPy lfilter) | — | 2.498 | — | 0.263 |
| Parakeet (1T) | — | 31.309 | — | 0.225 |
| SciPy (lfilter) | — | 63.271 | — | 0.061 |
| Numba (1T) | — | 21.432 | — | 0.184 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.148 | 13.348 | 0.681 | 0.559 |
| Parakeet (comprehension) | 4.140 | 13.544 | 0.604 | 0.533 |
| PyTorch (torch.compile) | 0.361 | — | 1.502 | — |
| JAX (jit) | 0.833 | — | 0.432 | — |
| Parakeet (loop, 1T) | — | 310.964 | — | 0.740 |
| NumPy (matmul + add.at) | — | 128.288 | — | 0.159 |
| Numba (parallel) | — | 13.039 | — | 3.141 |
| PyTorch (cdist + scatter) | — | 19.605 | — | 0.045 |
| scikit-learn (KMeans, 1 iter) | — | 57.845 | — | 0.095 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.10/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.738 | — | 0.501 |
| Parakeet (Myers, 1T) | — | 4.020 | — | 0.181 |
| Parakeet (naive DP, multicore) | — | 4.072 | — | 0.213 |
| edlib (C++ Myers) | — | 6.237 | — | 0.006 |
| rapidfuzz (C++ SIMD) | — | 5.189 | — | 0.005 |
| Numba (parallel) | — | 0.785 | — | 2.136 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.655 | — | 1.201 | — |
| PyTorch (torch.compile float32) | 0.748 | — | 2.100 | — |
| Parakeet (tiled, multicore) | — | 29.749 | — | 2.049 |
| Parakeet (tiled, 1T) | — | 23.027 | — | 0.460 |
| Parakeet (naive loop, 1T) | — | 64.365 | — | 0.216 |
| RDKit (C++ BulkTanimoto) | — | 289.093 | — | 0.242 |
| Numba (parallel) | — | 1.896 | — | 0.698 |
| SciPy (cdist jaccard) | — | 7,353.316 | — | 7.370 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.799 | 6.170 | 0.687 | 0.042 |
| Parakeet (par.map, multicore) | — | 1.377 | — | 4.205 |
| Parakeet (comprehension, multicore) | — | 1.209 | — | 3.297 |
| Parakeet (naive loop, 1T) | — | 10.704 | — | 1.972 |
| NumPy (batched SVD) | — | 20.896 | — | 0.021 |
| Biotite (batched f32) | — | 18.873 | — | 0.019 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 16.406 | — | 0.399 | — |
| PyTorch (scatter_add) | 0.836 | — | 0.028 | — |
| Parakeet (scatter, multicore) | — | 12.976 | — | 0.269 |
| Parakeet (scatter, 1T) | — | 14.662 | — | 0.183 |
| Parakeet (naive loop, 1T) | — | 17.863 | — | 0.204 |
| NumPy (6× bincount) | — | 25.880 | — | 0.025 |
| Numba (1T) | — | 6.908 | — | 0.217 |
| Numba (parallel) | — | 59.257 | — | 2.084 |
| PyTorch (scatter) | — | 11.414 | — | 0.022 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.213 | 1.264 | 0.537 | 0.309 |
| Parakeet (par.parfor) | 0.211 | 0.986 | 0.348 | 0.253 |
| Parakeet (NumPy) | 0.456 | 5.073 | 2.574 | 2.110 |
| PyTorch (torch.compile) | 0.077 | — | 1.896 | — |
| JAX (jit) | 0.253 | — | 0.340 | — |
| Parakeet (loop, 1T) | — | 8.722 | — | 0.233 |
| NumPy (broadcast) | — | 22.053 | — | 0.023 |
| Biotite (dihedral) | — | 27.460 | — | 0.027 |
| Numba (parallel) | — | 1.263 | — | 0.746 |
| PyTorch (vectorized) | — | 12.351 | — | 0.018 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.666 | — | 0.402 | — |
| Parakeet (filter_pairs) | 1.990 | — | 0.328 | — |
| PyTorch (cdist + nonzero) | 0.840 | — | 0.044 | — |
| Parakeet (cell list, multicore) | — | 1.506 | — | 0.627 |
| Parakeet (filtered comprehension) | — | 1.800 | — | 0.243 |
| Parakeet (par.filter_pairs) | — | 2.219 | — | 0.221 |
| Parakeet (loop, 1T) | — | 12.973 | — | 0.226 |
| SciPy (cKDTree.query_pairs) | — | 4.585 | — | 0.005 |
| Biotite (CellList) | — | 5.989 | — | 0.008 |
| Numba (parallel O(N^2)) | — | 3.650 | — | 1.082 |
| SciPy (cdist full matrix) | — | 77.129 | — | 0.083 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.028 | 0.343 |
| Parakeet (traceback, multicore) | 1.192 | 0.519 |
| Parakeet (traceback, 1T) | 21.835 | 0.464 |
| Biopython (C PairwiseAligner) | 14.810 | 0.016 |
| Biotite (Cython align_optimal) | 18.525 | 0.020 |
| parasail (C SIMD) | 9.172 | 0.009 |
| Numba (parallel) | 1.309 | 1.216 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.425 | 0.475 |
| Parakeet (c, 1T) | 8.645 | 0.417 |
| minimap2 (mappy, multithreaded) | 80.546 | 0.086 |
| minimap2 (mappy, 1T) | 1,036.221 | 1.157 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 137.917 | 0.482 |
| Parakeet (read comprehension) | 135.903 | 0.557 |
| Parakeet (rolling loop, 1T) | 401.315 | 0.662 |
| Numba (parallel rolling) | 462.869 | 3.458 |
| Biotite (KmerAlphabet) | 5,314.062 | 10.404 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.346 | 0.677 |
| Parakeet (k-mer + EM, multicore) | 132.267 | 0.599 |
| Parakeet (rolling EC + EM, 1T) | 73.814 | 0.574 |
| salmon quant (C++ CLI, multithreaded) | 1,006.287 | 1.010 |
| minimap2 (mappy, multithreaded) + EM | 3,051.347 | 2.965 |
| Numba (parallel EC + EM) | 70.043 | 3.935 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.376 | 1.343 |
| Parakeet (1T) | 23.122 | 0.029 |
| Numba (parallel, 32T) | 11.929 | 11.204 |
| isovar (openvax Python) | 11,496.453 | 11.377 |
| Python (pure reference) | 1,852.226 | 1.842 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.10/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.659 | 0.603 |
| Parakeet (pandas, dense keys) | 3.347 | 0.935 |
| Parakeet (SeriesGroupBy .agg) | 4.126 | 0.663 |
| Parakeet (pandas, dynamic keys) | 52.080 | 0.959 |
| Parakeet (direct pd.DataFrame) | 52.710 | 0.072 |
| pandas (eager) | 20.744 | 0.030 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 56.807 | 0.756 |
| Parakeet (direct pd.DataFrame) | 60.824 | 0.048 |
| pandas (eager) | 15.014 | 0.027 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.798 | 0.990 |
| Parakeet (direct pd.DataFrame) | 17.310 | 0.018 |
| pandas (eager) | 8.473 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.126 | 0.361 |
| Parakeet (direct pd.DataFrame) | 6.138 | 0.007 |
| pandas (eager) | 4.964 | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.097 | 0.556 |
| Parakeet (direct pd.Series) | 5.158 | 0.005 |
| pandas (eager) | 21.446 | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 6.706 | 0.574 |
| Parakeet (direct pd.Series) | 8.684 | 0.009 |
| pandas (eager) | 26.220 | 0.032 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.773 | 0.447 |
| pandas (eager, object str) | 20.826 | 0.024 |
| Parakeet (direct pd.Series Arrow) | 2.137 | 0.003 |
| pandas (eager, pyarrow str) | 23.990 | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.448 | 0.629 |
| Parakeet (direct pd.Series Float64) | 11.775 | 0.010 |
| pandas (eager) | 26.558 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.066 | 0.392 |
| Parakeet (direct pd.DataFrame) | 8.112 | 0.009 |
| pandas (eager) | 25.492 | 0.031 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.480 | 0.221 |
| Python class + NumPy (eager) | 1.518 | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.260 | 0.175 |
| Parakeet (Alphabet LUT) | 1.025 | 0.179 |
| Parakeet (loop, 1T) | 2.702 | 0.145 |
| NumPy (broadcast) | 16.050 | 0.017 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.480 | 0.604 |
| Parakeet (comprehension) | 0.488 | 0.374 |
| Parakeet (par.* combinators) | 0.520 | 0.385 |
| Parakeet (par.map) | 0.474 | 0.384 |
| Parakeet (for loop) | 0.518 | 0.373 |
| Numba (parallel) | 0.290 | 1.075 |
| Faiss (IndexFlatL2) | 0.054 | 0.003 |
| SciPy (cKDTree) | 8.425 | 0.013 |
| scikit-learn (brute) | 1.119 | 0.023 |
| PyKeOps | 0.079 | 4.744 |
| PyTorch (cdist) | 0.358 | 0.018 |
| NumPy | 15.097 | 0.017 |
| JAX jit (blocked GEMM) | 0.564 | 0.218 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.244 | 0.428 |
| Parakeet (par.nn helpers) | 1.301 | 0.309 |
| Parakeet (comprehension) | 0.736 | 0.275 |
| Parakeet (par.* combinators) | 1.246 | 0.301 |
| Parakeet (for loop) | 2.982 | 0.300 |
| Numba (parallel) | 0.727 | 1.820 |
| PyKeOps | 0.197 | 5.110 |
| SciPy (cdist) | 1.314 | 0.007 |
| PyTorch (cdist) | 0.660 | 0.007 |
| NumPy | 10.138 | 0.013 |
| JAX jit (blocked GEMM) | 2.199 | 0.096 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.409 | 0.002 |
| Parakeet (comprehension) | 1.404 | 0.001 |
| Parakeet (par.* combinators) | 1.343 | 0.001 |
| Parakeet (par.map) | 1.454 | 0.001 |
| Parakeet (for loop) | 1.359 | 0.001 |
| Numba (parallel) | 4.524 | 0.004 |
| Faiss (IndexFlatL2) | 0.741 | 0.002 |
| SciPy (cKDTree) | 12.252 | 0.017 |
| scikit-learn (brute) | 17.944 | 0.018 |
| PyKeOps | 2.140 | 0.005 |
| PyTorch (cdist) | 1.465 | 0.014 |
| NumPy | 300.978 | 0.304 |
| JAX jit (blocked GEMM) | 4.659 | 0.104 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.165 | 0.007 |
| Parakeet (par.nn helpers) | 5.215 | 0.005 |
| Parakeet (comprehension) | 3.353 | 0.004 |
| Parakeet (par.* combinators) | 5.315 | 0.005 |
| Parakeet (for loop) | 20.958 | 0.017 |
| Numba (parallel) | 5.710 | 0.007 |
| PyKeOps | 4.208 | 0.009 |
| SciPy (cdist) | 79.143 | 0.080 |
| PyTorch (cdist) | 21.055 | 0.024 |
| NumPy | 341.726 | 0.343 |
| JAX jit (blocked GEMM) | 11.565 | 0.116 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.230 | 0.314 |
| Parakeet (par.nn helpers) | 2.239 | 0.314 |
| Parakeet (par.* combinators) | 10.111 | 0.909 |
| PyTorch SDPA | 0.333 | 0.004 |
| NumPy | 6.873 | 0.017 |
| JAX jit (causal SDPA) | 2.996 | 0.107 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.165 | 0.290 |
| Parakeet (par.nn helpers) | 2.177 | 0.293 |
| Parakeet (par.* combinators) | 36.476 | 0.288 |
| PyTorch (cross_entropy) | 0.550 | 0.004 |
| NumPy | 3.825 | 0.012 |
| JAX jit (blocked logsumexp) | 3.301 | 0.161 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.599 | 0.287 |
| Parakeet (comprehension) | 0.592 | 0.277 |
| Parakeet (NumPy broadcast) | 0.576 | 0.275 |
| Parakeet (for loop) | 0.597 | 0.267 |
| Numba (parallel) | 0.590 | 2.483 |
| Numba (serial) | 0.259 | 0.355 |
| PyTorch (scatter_add) | 0.439 | 0.001 |
| NumPy | 0.701 | 0.001 |
| JAX jit (segment sum) | 0.688 | 0.111 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.10 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`a8c75c08e897`](https://github.com/iskandr/parakeet/commit/a8c75c08e89718362b48f3ee630d9307e4b32173).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-cC8pFyrsDCTbzM6w7Fz0sB) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-A2TDgVTRnHUCflsIXnY4iU) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-LSPyBe0t5t4aceLCtNDStM) · [index_networks](https://modal.com/apps/iskandr/main/ap-6PKNwLvGpWL4QiMj0iiToV) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-65yRVia21yJdNdMZO8tKPC) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-vuCtXadmGkO6l73DsC028s) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-TRgvPLwf0SzanIG04HwEDC) · [torch_interop](https://modal.com/apps/iskandr/main/ap-wfG6s6bkRQUg8nBJ3RXvW7) · [nanogpt](https://modal.com/apps/iskandr/main/ap-GxGULZUnVYB9RhbzX6yNma) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-OWCcGxgONrWtldyqdNRxPm)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-pUo7amiqiamXRkdAtY5YKh) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-l5Rvf8iKQaQ3wkje4RrSBL) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-TFLbIl8Se9QotqVVHuv5KT) · [index_networks](https://modal.com/apps/iskandr/main/ap-vAY0bNlIXgbH1VRHdC9Ck0) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-yHqmFG5MEuecyuEyaqKqLR) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-59OPktHoRNtVZM9hoGSd39) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-02FX9UWK5lqxH6wmSrppkB) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-ajUOJXHa789uVS2tqjTYWT) · [torch_interop](https://modal.com/apps/iskandr/main/ap-8faUfvbQBbrPmm054ReJL9) · [nanogpt](https://modal.com/apps/iskandr/main/ap-eXHyVenmiipTJZI5nenELN) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-6aleTVmcPaiWakxBwLNbMB)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.10/benchmarks)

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
| Parakeet (planned) | 0.195 | 0.419 | 0.646 | 0.592 |
| Parakeet (source order) | 213.935 | 17.125 | 1.070 | 0.210 |
| JAX jit (factored) | 0.180 | 0.639 | 0.179 | 0.148 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.191 | 0.753 | 0.449 | 0.194 |
| Parakeet (source order) | 0.810 | 0.642 | 0.314 | 0.168 |
| JAX jit (factored) | 0.169 | 0.219 | 0.142 | 0.050 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.146 | 0.619 | 0.460 | 0.210 |
| Parakeet (source order) | 0.865 | 0.674 | 0.349 | 0.196 |
| JAX jit (factored) | 0.172 | 0.311 | 0.117 | 0.061 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.413 | 2.997 | 1.124 | 0.641 |
| JAX jit (sorted segment reductions) | 1.123 | 5.550 | 0.807 | 0.456 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.562 | 1.752 | 0.628 | 0.565 |
| JAX jit (rolling hyperplanes) | 2.960 | 4.045 | 0.177 | 0.466 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.909 | 1.501 | 0.352 | 0.446 |
| Parakeet (Arrow input) | 4.894 | 4.323 | 0.247 | 0.197 |
| pandas Categorical | — | 0.036 | — | 0.003 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.180 | 1.133 | 0.198 | 0.160 |
| JAX jit (static dictionary) | 0.168 | 0.143 | 0.078 | 0.128 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.244 | 1.402 | 0.278 | 0.693 |
| JAX jit (packed gather) | 0.170 | 1.263 | 0.094 | 0.191 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 7.148 | 1.511 | 1.332 | 0.508 |
| PyTorch eager | 0.045 | 0.319 | 0.106 | 0.032 |
| torch.compile | 0.083 | 0.292 | 3.604 | 16.936 |

<!-- end measurements -->
