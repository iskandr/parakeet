# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.6 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.6) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.172 | 437.023 | 0.680 | 0.966 |
| Parakeet (comprehension) | 30.168 | 440.168 | 0.564 | 0.791 |
| Parakeet (par.* combinators) | 32.379 | 438.252 | 0.566 | 0.754 |
| Parakeet (par.map) | 30.174 | 440.601 | 0.232 | 0.734 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.251 | — | 0.215 | — |
| torch.compile | 17.310 | — | 5.095 | — |
| torch.compile (broadcast) | 73.709 | — | 6.725 | — |
| JAX jit | 130.047 | — | 0.342 | — |
| JAX jit (blocked GEMM) | 24.408 | 840.897 | 1.847 | 1.141 |
| Faiss (IndexFlatL2) | 18.389 | 64.411 | 0.093 | 0.073 |
| PyKeOps | 42.648 | 970.297 | 0.159 | 5.060 |
| Numba (parallel) | — | 1,208.598 | — | 2.259 |
| SciPy (cKDTree) | — | 2,598.911 | — | 2.754 |
| scikit-learn (brute) | — | 7,669.697 | — | 7.677 |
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
| Parakeet (NumPy style) · untiled | 6.385 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.129 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.398 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.143 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.136 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.193 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.147 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.198 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.155 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.420 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.167 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.424 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.037 | 2,232.923 | 1.805 | 2.626 |
| Parakeet (par.nn helpers) | 68.177 | 2,185.269 | 0.329 | 2.467 |
| Parakeet (comprehension) | 67.812 | 1,389.469 | 0.986 | 1.665 |
| Parakeet (par.* combinators) | 68.201 | 2,176.125 | 0.321 | 2.559 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.614 | — | 0.088 | — |
| torch.compile | 34.362 | — | 3.595 | — |
| torch.compile (broadcast) | 90.989 | — | 2.834 | — |
| JAX jit | 148.350 | — | 7.950 | — |
| JAX jit (blocked GEMM) | 48.725 | 3,857.661 | 1.552 | 3.928 |
| PyKeOps | 46.388 | 1,904.021 | 0.134 | 5.594 |
| Numba (parallel) | — | 1,949.413 | — | 3.205 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.596 | 2,522.101 | 2.178 | 2.838 |
| Parakeet (par.nn helpers) | 27.642 | 2,483.158 | 0.341 | 2.816 |
| Parakeet (par.* combinators) | 46.556 | 5,050.315 | 2.773 | 5.824 |
| CuPy | 122.970 | — | 4.502 | — |
| PyTorch SDPA | 12.429 | 133.446 | 0.056 | 0.146 |
| torch.compile | 12.482 | — | 0.105 | — |
| JAX jit | 22.325 | — | 3.436 | — |
| JAX jit (causal SDPA) | 22.309 | 1,228.141 | 0.509 | 1.516 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.721 | 4.826 | 0.418 | 0.308 |
| Parakeet (comprehension) | 13.573 | 5.173 | 0.380 | 0.237 |
| Parakeet (NumPy broadcast) | 13.400 | 4.789 | 0.272 | 0.227 |
| Parakeet (for loop) | 13.401 | 5.135 | 0.302 | 0.248 |
| CuPy | 26.340 | — | 0.815 | — |
| PyTorch (scatter_add) | 26.333 | 61.068 | 0.064 | 0.081 |
| torch.compile | 13.196 | — | 0.794 | — |
| JAX jit | 13.100 | — | 0.169 | — |
| JAX jit (segment sum) | 25.198 | 51.267 | 0.145 | 0.128 |
| Numba (parallel) | — | 7.849 | — | 1.948 |
| Numba (serial) | — | 32.998 | — | 0.303 |
| NumPy | — | 102.414 | — | 0.100 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.235 | 0.889 |
| Parakeet (pure BFS, multicore) | 12.474 | 0.947 |
| Parakeet (BFS->DFS, 1T) | 26.660 | 1.058 |
| Parakeet (BFS->DFS, multicore) | 12.288 | 1.183 |
| scikit-learn (HistGB) | 68.639 | 0.109 |
| LightGBM (1 tree) | 4.615 | 0.036 |
| XGBoost (hist, 1 tree) | 3.401 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.866 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.812 | 0.007 |
| Parakeet (BFS->DFS, 1T) | 10.816 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.252 | 0.006 |
| scikit-learn (HistGB) | 53.067 | 0.068 |
| LightGBM (1 tree) | 7.265 | 0.029 |
| XGBoost (hist, 1 tree) | 3.278 | 0.031 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.525 | 3,151.917 | 1.350 | 3.402 |
| Parakeet (par.nn helpers) | 37.592 | 3,155.408 | 0.241 | 3.332 |
| Parakeet (par.* combinators) | 86.700 | 127,141.515 | 1.483 | 120.267 |
| CuPy | 74.763 | — | 0.552 | — |
| PyTorch (cross_entropy) | 21.448 | 607.381 | 0.022 | 0.694 |
| torch.compile | 11.721 | — | 1.520 | — |
| JAX jit | 15.433 | — | 5.007 | — |
| JAX jit (blocked logsumexp) | 21.389 | 1,016.673 | 1.317 | 1.086 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.722 | 25.970 | 0.602 | 0.145 | 0 | 0 | — |
| Parakeet functional FP32 | 4.355 | 36.239 | 14.031 | 11.371 | 7.5e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.801 | — | 10.082 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.541 | — | 13.130 | — | 7.6e-05 | — | 112 |
| torch.compile FP32 | 2.731 | 19.247 | 15.159 | 28.413 | 6.1e-08 | 1e-07 | — |
| torch.compile TF32 | 2.849 | — | 5.711 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 2.941 | — | 9.123 | — | 7e-05 | — | — |
| JAX jit FP32 | 3.211 | 34.421 | 38.368 | 1.641 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.208 | — | 13.207 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.928 | 34.444 | 10.376 | 0.779 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.726 | — | 5.105 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 43.206 | — | 11.065 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.150 | 218.549 | 0.032 | 0.475 | 0 | 0 | — |
| Parakeet functional FP32 | 24.492 | 336.310 | 24.781 | 29.515 | 2.5e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.472 | — | 20.819 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.043 | — | 27.301 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.457 | 150.420 | 16.970 | 19.159 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.025 | — | 13.320 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 4.681 | — | 12.419 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.396 | 268.100 | 50.459 | 1.372 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.244 | — | 16.794 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.361 | 255.574 | 15.349 | 1.245 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.988 | — | 7.002 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 349.969 | — | 28.333 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.254 | 906.875 | 0.066 | 1.994 | 0 | 0 | — |
| Parakeet functional FP32 | 107.779 | 1,602.008 | 53.004 | 56.877 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.310 | — | 44.017 | — | 8.2e-05 (6 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.246 | — | 53.829 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.647 | 787.593 | 27.892 | 33.249 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.556 | — | 24.914 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.111 | — | 0.030 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.891 | 1,162.131 | 48.851 | 2.549 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.410 | — | 20.317 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.593 | 1,112.798 | 16.647 | 2.434 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.744 | — | 8.500 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,681.350 | — | 58.081 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.6/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 18.139 | 0.872 |
| Parakeet TF32 PTX | 12.904 | 42.282 |
| Parakeet TF32 NVRTC | 10.436 | 39.530 |
| Parakeet TF32 nvcc | 10.769 | 38.752 |
| torch.compile FP32 | 9.520 | 21.098 |
| torch.compile TF32 | 6.269 | 11.863 |
| torch.compile SDPA TF32 | 6.340 | 11.412 |
| JAX jit FP32 | 12.348 | 74.173 |
| JAX jit TF32 | 7.461 | 25.715 |
| JAX tuned (QKV + SDPA) FP32 | 14.627 | 25.687 |
| JAX tuned (QKV + SDPA) TF32 | 5.943 | 12.578 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.744 | 907.096 | 0.475 | 2.226 |
| Parakeet (2D comprehension) | 24.648 | 785.612 | 0.324 | 1.019 |
| PyTorch (CUDA eager) | 301.860 | — | 0.405 | — |
| PyTorch (CUDA torch.compile) | 16.209 | — | 99.234 | — |
| JAX (CUDA jit) | 29.748 | — | 6.162 | — |
| Numba (parallel) | — | 763.888 | — | 1.506 |
| PyTorch (shifted stencil) | — | 11,837.457 | — | 11.674 |
| JAX (jit shifted stencil) | — | 1,628.744 | — | 2.229 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 50.795 | 647.817 | 1.971 | 1.016 |
| Parakeet (online parfor, O(N) mem) | 1,173.503 | 932.227 | 1.489 | 1.148 |
| PyTorch (CUDA eager) | 46.570 | — | 0.400 | — |
| PyTorch (CUDA torch.compile) | 16.040 | — | 24.909 | — |
| JAX (CUDA jit) | 12.293 | — | 3.164 | — |
| SciPy (cdist + logsumexp) | — | 11,550.321 | — | 11.493 |
| Numba (parallel online) | — | 1,030.056 | — | 2.693 |
| PyTorch (cdist + logsumexp) | — | 2,382.374 | — | 2.491 |
| JAX (jit + logsumexp) | — | 838.250 | — | 1.147 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.361 | 515.883 | 0.289 | 0.748 |
| Parakeet (NumPy vectorized) | 11.596 | 535.078 | 0.493 | 0.830 |
| PyTorch (CUDA eager) | 872.430 | — | 0.881 | — |
| JAX (CUDA jit) | 34.452 | — | 0.185 | — |
| NumPy (vectorized RK4) | — | 30,272.436 | — | 39.745 |
| Numba (parallel) | — | 534.139 | — | 0.940 |
| PyTorch (vectorized RK4) | — | 7,184.560 | — | 7.327 |
| JAX (jit + fori_loop) | — | 4,058.489 | — | 4.168 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 2,219.116 | 133.295 | 1.221 | 0.356 |
| Parakeet (par.value_and_grad) | 74.008 | 910.494 | 0.782 | 1.248 |
| Parakeet (closed-form grad) | 72.497 | 804.313 | 0.743 | 1.123 |
| PyTorch (CUDA autograd) | 35.466 | — | 0.138 | — |
| JAX (CUDA jit + value_and_grad) | 31.295 | — | 0.404 | — |
| NumPy (vectorized GD) | — | 825.812 | — | 0.721 |
| Numba (parallel) | — | 210.750 | — | 1.265 |
| PyTorch (autograd GD) | — | 5,472.945 | — | 5.170 |
| JAX (jit + value_and_grad) | — | 3,465.704 | — | 3.264 |
| scikit-learn (L-BFGS solver) | — | 198.531 | — | 0.289 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.618 | 18.634 | 0.316 | 0.463 |
| JAX (sorted segment sum) | 6.661 | — | 0.168 | — |
| Parakeet (comprehension) | — | 19.686 | — | 0.245 |
| Parakeet (loop, 1T) | — | 33.265 | — | 0.269 |
| SciPy (scipy.sparse CSR) | — | 40.958 | — | 0.043 |
| Numba (parallel) | — | 29.573 | — | 0.809 |
| PyTorch (sparse CSR mm) | — | 21.270 | — | 0.074 |
| JAX (jit segment_sum) | — | 134.433 | — | 0.313 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.594 | 1.637 | 0.346 | 0.199 |
| JAX (batched anti-diagonals) | 4.389 | — | 0.142 | — |
| Parakeet (loop, 1T) | — | 31.142 | — | 0.211 |
| Numba (parallel) | — | 2.177 | — | 0.875 |
| NumPy (anti-diagonal batched) | — | 947.040 | — | 0.989 |
| PyTorch (anti-diagonal batched) | — | 163.707 | — | 0.168 |
| JAX (vmap + lax.scan) | — | 52.385 | — | 0.350 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.193 | 2.226 | 0.384 | 0.259 |
| JAX (jit + lax.scan) | 3.592 | 39.875 | 0.142 | 0.211 |
| NumPy (batched vectorized) | — | 387.915 | — | 0.419 |
| Numba (parallel) | — | 2.625 | — | 1.440 |
| PyTorch (batched vectorized) | — | 76.024 | — | 0.076 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.306 | 12.871 | 0.374 | 2.133 |
| Parakeet (par.map) | 0.302 | — | 0.274 | — |
| Parakeet (comprehension) | 0.312 | 16.824 | 0.268 | 0.210 |
| PyTorch (torch.compile) | 0.141 | — | 3.196 | — |
| PyTorch (eager) | 0.663 | — | 0.063 | — |
| JAX (jit) | 0.328 | — | 0.197 | — |
| Parakeet (par operators) | — | 17.878 | — | 0.230 |
| Parakeet (loop, 1T) | — | 18.089 | — | 0.215 |
| NumPy (broadcast) | — | 169.932 | — | 0.234 |
| Numba (parallel) | — | 3.945 | — | 1.123 |
| Numba (1T) | — | 89.537 | — | 0.353 |
| PyTorch (CPU) | — | 20.350 | — | 0.087 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.219 | — | 0.261 | — |
| Parakeet (comprehension) | 0.219 | 3.838 | 0.265 | 0.249 |
| JAX (jit) | 4.342 | — | 0.132 | — |
| Parakeet (par operators) | — | 4.071 | — | 0.223 |
| Parakeet (loop, 1T) | — | 93.304 | — | 0.284 |
| NumPy (vectorized) | — | 582.357 | — | 0.607 |
| Numba (parallel) | — | 7.023 | — | 0.693 |
| Numba (1T) | — | 87.555 | — | 0.316 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.165 | — | 0.263 | — |
| Parakeet (NumPy) | 2.352 | 20.159 | 1.778 | 0.578 |
| Parakeet (comprehension) | 8.826 | 3.818 | 1.800 | 0.276 |
| PyTorch (torch.compile) | 0.416 | — | 1.220 | — |
| JAX (jit) | 0.498 | — | 1.444 | — |
| Parakeet (par operators) | — | 2.782 | — | 0.234 |
| Parakeet (loop, 1T) | — | 62.083 | — | 0.320 |
| NumPy (broadcast) | — | 1,016.528 | — | 1.037 |
| Numba (parallel) | — | 3.308 | — | 0.546 |
| PyTorch (broadcast) | — | 104.163 | — | 0.082 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.955 | 15.323 | 0.470 | 0.418 |
| Parakeet (par.parfor) | 24.315 | — | 0.315 | — |
| Parakeet (comprehension) | 0.760 | 16.688 | 0.326 | 0.349 |
| PyTorch (torch.compile) | 0.295 | — | 4.427 | — |
| JAX (jit) | 2.140 | — | 0.069 | — |
| Parakeet (par operators) | — | 9.073 | — | 0.297 |
| Parakeet (loop, 1T) | — | 58.849 | — | 0.351 |
| NumPy (slicing) | — | 36.218 | — | 0.028 |
| Numba (parallel) | — | 8.386 | — | 0.521 |
| PyTorch (conv2d) | — | 44.142 | — | 0.070 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.416 | — | 0.263 | — |
| JAX (associative_scan) | 0.912 | — | 1.487 | — |
| Parakeet (parallel scan) | — | 13.002 | — | 0.233 |
| Parakeet (SciPy lfilter) | — | 13.149 | — | 0.246 |
| Parakeet (1T) | — | 30.272 | — | 0.216 |
| SciPy (lfilter) | — | 62.383 | — | 0.063 |
| Numba (1T) | — | 22.662 | — | 0.155 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.082 | 12.766 | 0.773 | 0.500 |
| Parakeet (comprehension) | 4.087 | 12.743 | 0.683 | 0.516 |
| PyTorch (torch.compile) | 0.444 | — | 1.964 | — |
| JAX (jit) | 0.905 | — | 0.503 | — |
| Parakeet (loop, 1T) | — | 305.803 | — | 0.716 |
| NumPy (matmul + add.at) | — | 128.126 | — | 0.132 |
| Numba (parallel) | — | 12.692 | — | 3.123 |
| PyTorch (cdist + scatter) | — | 18.650 | — | 0.040 |
| scikit-learn (KMeans, 1 iter) | — | 56.269 | — | 0.101 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.6/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.610 | — | 0.462 |
| Parakeet (Myers, 1T) | — | 3.827 | — | 0.176 |
| Parakeet (naive DP, multicore) | — | 3.201 | — | 0.198 |
| edlib (C++ Myers) | — | 5.714 | — | 0.005 |
| rapidfuzz (C++ SIMD) | — | 4.319 | — | 0.004 |
| Numba (parallel) | — | 0.721 | — | 1.863 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.638 | — | 1.380 | — |
| PyTorch (torch.compile float32) | 0.766 | — | 2.646 | — |
| Parakeet (tiled, multicore) | — | 17.278 | — | 1.410 |
| Parakeet (tiled, 1T) | — | 18.186 | — | 0.427 |
| Parakeet (naive loop, 1T) | — | 56.155 | — | 0.202 |
| RDKit (C++ BulkTanimoto) | — | 236.017 | — | 0.236 |
| Numba (parallel) | — | 1.843 | — | 0.649 |
| SciPy (cdist jaccard) | — | 6,610.329 | — | 6.699 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.980 | 5.583 | 0.801 | 0.047 |
| Parakeet (par.map, multicore) | — | 1.098 | — | 3.832 |
| Parakeet (comprehension, multicore) | — | 1.087 | — | 2.978 |
| Parakeet (naive loop, 1T) | — | 10.152 | — | 1.909 |
| NumPy (batched SVD) | — | 20.344 | — | 0.022 |
| Biotite (batched f32) | — | 18.644 | — | 0.019 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 23.478 | — | 0.458 | — |
| PyTorch (scatter_add) | 0.915 | — | 0.032 | — |
| Parakeet (scatter, multicore) | — | 14.369 | — | 0.260 |
| Parakeet (scatter, 1T) | — | 13.594 | — | 0.181 |
| Parakeet (naive loop, 1T) | — | 17.100 | — | 0.191 |
| NumPy (6× bincount) | — | 48.266 | — | 0.051 |
| Numba (1T) | — | 5.827 | — | 0.197 |
| Numba (parallel) | — | 59.552 | — | 2.093 |
| PyTorch (scatter) | — | 12.870 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.276 | 1.221 | 0.621 | 0.290 |
| Parakeet (par.parfor) | 0.268 | 1.433 | 0.395 | 0.247 |
| Parakeet (NumPy) | 0.480 | 5.187 | 2.953 | 1.947 |
| PyTorch (torch.compile) | 0.102 | — | 2.647 | — |
| JAX (jit) | 0.305 | — | 0.423 | — |
| Parakeet (loop, 1T) | — | 8.749 | — | 0.233 |
| NumPy (broadcast) | — | 21.967 | — | 0.024 |
| Biotite (dihedral) | — | 27.158 | — | 0.027 |
| Numba (parallel) | — | 1.252 | — | 0.699 |
| PyTorch (vectorized) | — | 11.138 | — | 0.016 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.708 | — | 0.457 | — |
| Parakeet (filter_pairs) | 2.031 | — | 0.370 | — |
| PyTorch (cdist + nonzero) | 0.894 | — | 0.036 | — |
| Parakeet (cell list, multicore) | — | 1.546 | — | 0.601 |
| Parakeet (filtered comprehension) | — | 1.812 | — | 0.234 |
| Parakeet (par.filter_pairs) | — | 2.192 | — | 0.213 |
| Parakeet (loop, 1T) | — | 12.581 | — | 0.222 |
| SciPy (cKDTree.query_pairs) | — | 4.516 | — | 0.005 |
| Biotite (CellList) | — | 6.096 | — | 0.007 |
| Numba (parallel O(N^2)) | — | 3.832 | — | 1.022 |
| SciPy (cdist full matrix) | — | 83.204 | — | 0.090 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 0.936 | 0.333 |
| Parakeet (traceback, multicore) | 1.076 | 0.434 |
| Parakeet (traceback, 1T) | 20.986 | 0.411 |
| Biopython (C PairwiseAligner) | 14.007 | 0.015 |
| Biotite (Cython align_optimal) | 18.008 | 0.020 |
| parasail (C SIMD) | 8.276 | 0.008 |
| Numba (parallel) | 1.224 | 1.170 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.271 | 0.470 |
| Parakeet (c, 1T) | 8.394 | 0.430 |
| minimap2 (mappy, multithreaded) | 86.500 | 0.095 |
| minimap2 (mappy, 1T) | 1,009.269 | 1.144 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 147.161 | 0.476 |
| Parakeet (read comprehension) | 150.592 | 0.539 |
| Parakeet (rolling loop, 1T) | 494.944 | 0.795 |
| Numba (parallel rolling) | 449.568 | 3.189 |
| Biotite (KmerAlphabet) | 4,881.561 | 8.709 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 8.779 | 0.601 |
| Parakeet (k-mer + EM, multicore) | 123.749 | 0.563 |
| Parakeet (rolling EC + EM, 1T) | 68.055 | 0.535 |
| salmon quant (C++ CLI, multithreaded) | 984.317 | 0.984 |
| minimap2 (mappy, multithreaded) + EM | 2,750.001 | 2.701 |
| Numba (parallel EC + EM) | 62.354 | 3.720 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 2.850 | 1.299 |
| Parakeet (1T) | 22.560 | 0.026 |
| Numba (parallel, 32T) | 11.438 | 10.317 |
| isovar (openvax Python) | 10,990.436 | 10.798 |
| Python (pure reference) | 1,755.883 | 1.810 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.6/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.705 | 0.570 |
| Parakeet (pandas, dense keys) | 3.330 | 0.963 |
| Parakeet (SeriesGroupBy .agg) | 3.455 | 0.712 |
| Parakeet (pandas, dynamic keys) | 50.185 | 0.940 |
| Parakeet (direct pd.DataFrame) | 64.875 | 0.070 |
| pandas (eager) | 22.832 | 0.035 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 48.884 | 0.763 |
| Parakeet (direct pd.DataFrame) | 65.105 | 0.061 |
| pandas (eager) | 15.232 | 0.038 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.543 | 0.952 |
| Parakeet (direct pd.DataFrame) | 17.204 | 0.019 |
| pandas (eager) | 8.128 | 0.013 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.306 | 0.347 |
| Parakeet (direct pd.DataFrame) | 6.300 | 0.006 |
| pandas (eager) | 4.875 | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.197 | 0.540 |
| Parakeet (direct pd.Series) | 4.552 | 0.004 |
| pandas (eager) | 20.910 | 0.037 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 24.130 | 0.544 |
| Parakeet (direct pd.Series) | 8.758 | 0.021 |
| pandas (eager) | 26.421 | 0.033 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.662 | 0.446 |
| pandas (eager, object str) | 17.990 | 0.023 |
| Parakeet (direct pd.Series Arrow) | 1.766 | 0.002 |
| pandas (eager, pyarrow str) | 18.112 | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.061 | 0.642 |
| Parakeet (direct pd.Series Float64) | 10.353 | 0.010 |
| pandas (eager) | 26.512 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.054 | 0.385 |
| Parakeet (direct pd.DataFrame) | 7.834 | 0.009 |
| pandas (eager) | 23.874 | 0.028 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.419 | 0.211 |
| Python class + NumPy (eager) | 1.447 | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.250 | 0.177 |
| Parakeet (Alphabet LUT) | 0.952 | 0.183 |
| Parakeet (loop, 1T) | 2.731 | 0.152 |
| NumPy (broadcast) | 17.514 | 0.018 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.377 | 0.509 |
| Parakeet (comprehension) | 0.399 | 0.304 |
| Parakeet (par.* combinators) | 0.481 | 0.324 |
| Parakeet (par.map) | 0.425 | 0.320 |
| Parakeet (for loop) | 0.485 | 0.318 |
| Numba (parallel) | 0.216 | 0.837 |
| Faiss (IndexFlatL2) | 0.044 | 0.006 |
| SciPy (cKDTree) | 5.678 | 0.007 |
| scikit-learn (brute) | 0.850 | 0.017 |
| PyKeOps | 0.070 | 4.102 |
| PyTorch (cdist) | 0.357 | 0.018 |
| NumPy | 9.131 | 0.014 |
| JAX jit (blocked GEMM) | 1.446 | 0.178 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.152 | 0.351 |
| Parakeet (par.nn helpers) | 1.109 | 0.262 |
| Parakeet (comprehension) | 0.747 | 0.229 |
| Parakeet (par.* combinators) | 1.205 | 0.257 |
| Parakeet (for loop) | 2.486 | 0.274 |
| Numba (parallel) | 0.524 | 1.330 |
| PyKeOps | 0.143 | 4.070 |
| SciPy (cdist) | 0.950 | 0.006 |
| PyTorch (cdist) | 0.499 | 0.005 |
| NumPy | 9.815 | 0.012 |
| JAX jit (blocked GEMM) | 2.211 | 0.084 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.492 | 0.002 |
| Parakeet (comprehension) | 1.407 | 0.002 |
| Parakeet (par.* combinators) | 1.349 | 0.002 |
| Parakeet (par.map) | 1.370 | 0.002 |
| Parakeet (for loop) | 1.346 | 0.002 |
| Numba (parallel) | 3.542 | 0.004 |
| Faiss (IndexFlatL2) | 0.571 | 0.002 |
| SciPy (cKDTree) | 9.516 | 0.018 |
| scikit-learn (brute) | 14.166 | 0.015 |
| PyKeOps | 1.804 | 0.006 |
| PyTorch (cdist) | 1.098 | 0.012 |
| NumPy | 254.621 | 0.254 |
| JAX jit (blocked GEMM) | 5.393 | 0.092 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.897 | 0.006 |
| Parakeet (par.nn helpers) | 4.779 | 0.005 |
| Parakeet (comprehension) | 3.165 | 0.003 |
| Parakeet (par.* combinators) | 4.586 | 0.005 |
| Parakeet (for loop) | 19.145 | 0.014 |
| Numba (parallel) | 4.806 | 0.007 |
| PyKeOps | 3.435 | 0.006 |
| SciPy (cdist) | 65.529 | 0.060 |
| PyTorch (cdist) | 18.443 | 0.024 |
| NumPy | 266.276 | 0.268 |
| JAX jit (blocked GEMM) | 6.533 | 0.087 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.639 | 0.245 |
| Parakeet (par.nn helpers) | 1.653 | 0.252 |
| Parakeet (par.* combinators) | 8.763 | 0.827 |
| PyTorch SDPA | 0.233 | 0.003 |
| NumPy | 3.611 | 0.012 |
| JAX jit (causal SDPA) | 1.906 | 0.093 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.549 | 0.239 |
| Parakeet (par.nn helpers) | 1.589 | 0.232 |
| Parakeet (par.* combinators) | 14.474 | 0.212 |
| PyTorch (cross_entropy) | 0.264 | 0.005 |
| NumPy | 1.526 | 0.016 |
| JAX jit (blocked logsumexp) | 2.129 | 0.087 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.421 | 0.216 |
| Parakeet (comprehension) | 0.472 | 0.222 |
| Parakeet (NumPy broadcast) | 0.510 | 0.211 |
| Parakeet (for loop) | 0.433 | 0.211 |
| Numba (parallel) | 0.526 | 2.283 |
| Numba (serial) | 0.231 | 0.270 |
| PyTorch (scatter_add) | 0.400 | 0.001 |
| NumPy | 0.705 | 0.001 |
| JAX jit (segment sum) | 0.551 | 0.061 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.6 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`3ad24519f21e`](https://github.com/iskandr/parakeet/commit/3ad24519f21e5eeabffdd5b035f0f712ed014eee).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-Y4TfDI9n0a4HasUdQUnqnJ) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-a8ss3BUTjR3hEgXrVgTI6A) · [index_networks](https://modal.com/apps/iskandr/main/ap-eyiU582DaMWhmzmRkfGs9D) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-QRmwyEGeL8VxucxVkYNubt) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-NOXJCCQjJXH7WB7Qd4whxg) · [nanogpt](https://modal.com/apps/iskandr/main/ap-v309J2OZ2kVeZRsvVeDyLO)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-lP00GXP7TzBDHGM5AaI3wt) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-QVDMWZkYQM8cYbDTiQS5ZV) · [index_networks](https://modal.com/apps/iskandr/main/ap-sM2EQEubn9uDJSz2sTOuqr) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-09cPRqJUya2K2I0jw74wpT) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-2io7ZA76VuSYrJTDbPgfOZ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-CY1PyhdA3K8WDxlwPksKQa) · [nanogpt](https://modal.com/apps/iskandr/main/ap-Z50UiR6UyHNWU8iU6EcWK8)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.6/benchmarks)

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
| Parakeet (planned) | 0.243 | 0.717 | 0.759 | 0.504 |
| Parakeet (source order) | 214.100 | 24.665 | 1.175 | 0.233 |
| JAX jit (factored) | 0.290 | 0.560 | 0.250 | 0.143 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.213 | 0.713 | 0.524 | 0.207 |
| Parakeet (source order) | 0.841 | 0.476 | 0.369 | 0.185 |
| JAX jit (factored) | 0.258 | 0.146 | 0.201 | 0.088 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.259 | 0.674 | 0.510 | 0.227 |
| Parakeet (source order) | 0.900 | 0.890 | 0.411 | 0.255 |
| JAX jit (factored) | 0.473 | 0.590 | 0.172 | 0.072 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.391 | 3.750 | 0.972 | 0.685 |
| JAX jit (sorted segment reductions) | 0.828 | 5.743 | 0.711 | 0.489 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

<!-- end measurements -->
