# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.9 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.9) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.335 | 462.478 | 0.678 | 1.218 |
| Parakeet (comprehension) | 30.343 | 439.208 | 0.589 | 0.916 |
| Parakeet (par.* combinators) | 32.572 | 475.767 | 0.592 | 0.895 |
| Parakeet (par.map) | 30.345 | 430.204 | 0.236 | 0.884 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 41.522 | — | 0.219 | — |
| torch.compile | 19.723 | — | 5.411 | — |
| torch.compile (broadcast) | 80.940 | — | 6.828 | — |
| JAX jit | 130.254 | — | 0.309 | — |
| JAX jit (blocked GEMM) | 24.744 | 858.908 | 1.859 | 1.019 |
| Faiss (IndexFlatL2) | 18.050 | 2,205.522 | 0.090 | 2.212 |
| PyKeOps | 42.689 | 1,204.880 | 0.148 | 6.235 |
| Numba (parallel) | — | 1,735.964 | — | 3.083 |
| SciPy (cKDTree) | — | 2,612.135 | — | 3.310 |
| scikit-learn (brute) | — | 10,230.112 | — | 10.278 |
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
| Parakeet (NumPy style) · untiled | 6.391 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.140 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.398 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.152 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.140 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.203 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.154 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.213 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.192 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.506 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.262 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.457 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.319 | 1,871.170 | 1.829 | 2.426 |
| Parakeet (par.nn helpers) | 68.308 | 2,096.667 | 0.331 | 2.248 |
| Parakeet (comprehension) | 68.499 | 1,392.529 | 0.984 | 1.722 |
| Parakeet (par.* combinators) | 68.322 | 1,874.961 | 0.331 | 2.263 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 87.510 | — | 0.091 | — |
| torch.compile | 37.531 | — | 3.701 | — |
| torch.compile (broadcast) | 99.416 | — | 3.002 | — |
| JAX jit | 150.567 | — | 7.238 | — |
| JAX jit (blocked GEMM) | 49.165 | 3,974.803 | 1.631 | 5.141 |
| PyKeOps | 46.869 | 2,440.957 | 0.136 | 7.405 |
| Numba (parallel) | — | 2,486.165 | — | 4.272 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.784 | 3,182.682 | 2.279 | 3.335 |
| Parakeet (par.nn helpers) | 27.776 | 3,248.702 | 0.339 | 3.666 |
| Parakeet (par.* combinators) | 46.627 | 5,644.535 | 2.831 | 6.807 |
| CuPy | 128.621 | — | 4.699 | — |
| PyTorch SDPA | 14.228 | 236.395 | 0.060 | 0.203 |
| torch.compile | 14.301 | — | 0.102 | — |
| JAX jit | 25.113 | — | 3.531 | — |
| JAX jit (causal SDPA) | 25.057 | 1,986.088 | 0.474 | 2.202 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.414 | 20.267 | 0.412 | 0.396 |
| Parakeet (comprehension) | 13.414 | 26.761 | 0.370 | 0.306 |
| Parakeet (NumPy broadcast) | 13.420 | 27.195 | 0.270 | 0.300 |
| Parakeet (for loop) | 13.412 | 27.778 | 0.306 | 0.314 |
| CuPy | 26.355 | — | 0.853 | — |
| PyTorch (scatter_add) | 26.317 | 74.625 | 0.063 | 0.081 |
| torch.compile | 13.204 | — | 0.815 | — |
| JAX jit | 13.024 | — | 0.152 | — |
| JAX jit (segment sum) | 16.501 | 61.940 | 0.138 | 0.165 |
| Numba (parallel) | — | 23.385 | — | 2.463 |
| Numba (serial) | — | 45.075 | — | 0.449 |
| NumPy | — | 115.764 | — | 0.118 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 12.761 | 0.658 |
| Parakeet (pure BFS, multicore) | 8.933 | 0.740 |
| Parakeet (BFS->DFS, 1T) | 16.082 | 0.830 |
| Parakeet (BFS->DFS, multicore) | 9.439 | 0.847 |
| scikit-learn (HistGB) | 57.205 | 0.090 |
| LightGBM (1 tree) | 4.322 | 0.028 |
| XGBoost (hist, 1 tree) | 2.968 | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 5.398 | 0.006 |
| Parakeet (pure BFS, multicore) | 5.652 | 0.006 |
| Parakeet (BFS->DFS, 1T) | 5.669 | 0.006 |
| Parakeet (BFS->DFS, multicore) | 5.303 | 0.006 |
| scikit-learn (HistGB) | 46.901 | 0.047 |
| LightGBM (1 tree) | 6.640 | 0.023 |
| XGBoost (hist, 1 tree) | 3.175 | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.169 | 9,459.597 | 1.430 | 9.393 |
| Parakeet (par.nn helpers) | 38.111 | 9,021.767 | 0.236 | 10.517 |
| Parakeet (par.* combinators) | 87.354 | 182,259.365 | 1.501 | 175.131 |
| CuPy | 79.159 | — | 0.588 | — |
| PyTorch (cross_entropy) | 21.068 | 839.057 | 0.020 | 0.898 |
| torch.compile | 14.090 | — | 1.634 | — |
| JAX jit | 16.348 | — | 4.811 | — |
| JAX jit (blocked logsumexp) | 22.637 | 2,059.248 | 1.236 | 1.985 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.724 | 36.108 | 0.627 | 0.202 | 0 | 0 | — |
| Parakeet functional FP32 | 5.129 | 35.822 | 13.401 | 11.053 | 8.3e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.595 | — | 9.662 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.593 | — | 12.050 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 2.513 | 12.773 | 13.488 | 26.158 | 3.8e-08 | 1e-07 | — |
| torch.compile TF32 | 2.561 | — | 5.361 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 2.607 | — | 8.215 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.527 | 29.494 | 36.757 | 1.525 | 1.4e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.890 | — | 12.518 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.875 | 27.815 | 9.028 | 0.731 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.593 | — | 4.994 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 74.334 | — | 10.822 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.639 | 193.463 | 0.044 | 0.562 | 0 | 0 | — |
| Parakeet functional FP32 | 24.594 | 302.684 | 23.795 | 26.497 | 2.1e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 9.695 | — | 20.804 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 11.183 | — | 26.303 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.420 | 135.964 | 15.915 | 19.705 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.442 | — | 12.475 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.471 | — | 11.907 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.130 | 261.070 | 48.412 | 1.299 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.608 | — | 16.296 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.209 | 245.479 | 14.916 | 1.183 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.399 | — | 6.618 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 369.277 | — | 25.666 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.880 | 929.477 | 0.085 | 1.661 | 0 | 0 | — |
| Parakeet functional FP32 | 106.233 | 1,711.789 | 48.980 | 55.079 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 30.722 | — | 43.192 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.368 | — | 50.851 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.639 | 931.675 | 23.738 | 34.374 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.783 | — | 23.832 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.653 | — | 0.029 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.833 | 1,704.518 | 46.426 | 3.073 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.947 | — | 17.815 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.739 | 1,715.449 | 17.040 | 2.843 | 1.8e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.438 | — | 7.849 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,981.431 | — | 53.940 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.9/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 14.180 | 0.634 |
| Parakeet TF32 PTX | 11.706 | 30.124 |
| Parakeet TF32 NVRTC | 9.382 | 27.645 |
| Parakeet TF32 nvcc | 9.493 | 27.658 |
| torch.compile FP32 | 8.307 | 14.531 |
| torch.compile TF32 | 4.209 | 8.461 |
| torch.compile SDPA TF32 | 4.245 | 7.918 |
| JAX jit FP32 | 18.885 | 51.827 |
| JAX jit TF32 | 6.714 | 17.679 |
| JAX tuned (QKV + SDPA) FP32 | 10.148 | 14.914 |
| JAX tuned (QKV + SDPA) TF32 | 5.280 | 6.794 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 33.543 | 938.462 | 0.478 | 2.530 |
| Parakeet (2D comprehension) | 24.646 | 806.179 | 0.328 | 0.996 |
| PyTorch (CUDA eager) | 301.904 | — | 0.406 | — |
| PyTorch (CUDA torch.compile) | 16.331 | — | 98.402 | — |
| JAX (CUDA jit) | 29.920 | — | 6.252 | — |
| Numba (parallel) | — | 789.230 | — | 1.421 |
| PyTorch (shifted stencil) | — | 12,723.871 | — | 12.242 |
| JAX (jit shifted stencil) | — | 1,510.271 | — | 2.019 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 50.220 | 643.169 | 1.940 | 1.029 |
| Parakeet (online parfor, O(N) mem) | 1,172.102 | 935.222 | 1.491 | 1.150 |
| PyTorch (CUDA eager) | 46.522 | — | 0.281 | — |
| PyTorch (CUDA torch.compile) | 16.139 | — | 25.275 | — |
| JAX (CUDA jit) | 12.326 | — | 3.116 | — |
| SciPy (cdist + logsumexp) | — | 12,158.022 | — | 11.776 |
| Numba (parallel online) | — | 1,070.857 | — | 2.689 |
| PyTorch (cdist + logsumexp) | — | 2,144.804 | — | 2.120 |
| JAX (jit + logsumexp) | — | 795.683 | — | 0.850 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.356 | 591.213 | 0.295 | 0.729 |
| Parakeet (NumPy vectorized) | 9.668 | 593.850 | 0.494 | 0.863 |
| PyTorch (CUDA eager) | 870.465 | — | 0.871 | — |
| JAX (CUDA jit) | 34.480 | — | 0.179 | — |
| NumPy (vectorized RK4) | — | 32,104.096 | — | 32.511 |
| Numba (parallel) | — | 531.173 | — | 0.973 |
| PyTorch (vectorized RK4) | — | 1,936.499 | — | 2.610 |
| JAX (jit + fori_loop) | — | 4,206.188 | — | 4.079 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,980.599 | 144.916 | 2.004 | 0.369 |
| Parakeet (par.value_and_grad) | 74.364 | 790.862 | 0.767 | 1.071 |
| Parakeet (closed-form grad) | 72.623 | 718.896 | 0.733 | 1.167 |
| PyTorch (CUDA autograd) | 35.130 | — | 0.110 | — |
| JAX (CUDA jit + value_and_grad) | 31.215 | — | 0.404 | — |
| NumPy (vectorized GD) | — | 656.496 | — | 0.667 |
| Numba (parallel) | — | 192.485 | — | 1.259 |
| PyTorch (autograd GD) | — | 4,014.555 | — | 4.313 |
| JAX (jit + value_and_grad) | — | 2,451.762 | — | 2.421 |
| scikit-learn (L-BFGS solver) | — | 214.880 | — | 0.210 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.394 | 20.267 | 0.321 | 0.479 |
| JAX (sorted segment sum) | 6.687 | — | 0.165 | — |
| Parakeet (comprehension) | — | 21.809 | — | 0.287 |
| Parakeet (loop, 1T) | — | 18.730 | — | 0.290 |
| SciPy (scipy.sparse CSR) | — | 42.504 | — | 0.042 |
| Numba (parallel) | — | 29.043 | — | 0.948 |
| PyTorch (sparse CSR mm) | — | 21.000 | — | 0.051 |
| JAX (jit segment_sum) | — | 133.885 | — | 0.321 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.599 | 1.636 | 0.346 | 0.185 |
| JAX (batched anti-diagonals) | 4.202 | — | 0.140 | — |
| Parakeet (loop, 1T) | — | 31.045 | — | 0.201 |
| Numba (parallel) | — | 2.009 | — | 0.882 |
| NumPy (anti-diagonal batched) | — | 946.027 | — | 1.004 |
| PyTorch (anti-diagonal batched) | — | 140.161 | — | 0.135 |
| JAX (vmap + lax.scan) | — | 43.633 | — | 0.291 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.039 | 2.035 | 0.388 | 0.219 |
| JAX (jit + lax.scan) | 3.150 | 33.800 | 0.135 | 0.190 |
| NumPy (batched vectorized) | — | 361.995 | — | 0.363 |
| Numba (parallel) | — | 1.773 | — | 1.352 |
| PyTorch (batched vectorized) | — | 44.211 | — | 0.051 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.443 | 6.354 | 0.358 | 1.643 |
| Parakeet (par.map) | 0.326 | — | 0.270 | — |
| Parakeet (comprehension) | 0.294 | 5.446 | 0.267 | 0.162 |
| PyTorch (torch.compile) | 0.141 | — | 2.856 | — |
| PyTorch (eager) | 0.665 | — | 0.070 | — |
| JAX (jit) | 0.363 | — | 0.179 | — |
| Parakeet (par operators) | — | 5.438 | — | 0.202 |
| Parakeet (loop, 1T) | — | 5.818 | — | 0.174 |
| NumPy (broadcast) | — | 89.938 | — | 0.107 |
| Numba (parallel) | — | 3.399 | — | 0.980 |
| Numba (1T) | — | 71.340 | — | 0.252 |
| PyTorch (CPU) | — | 25.139 | — | 0.088 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.220 | — | 0.266 | — |
| Parakeet (comprehension) | 0.221 | 3.188 | 0.266 | 0.166 |
| JAX (jit) | 4.307 | — | 0.144 | — |
| Parakeet (par operators) | — | 3.367 | — | 0.180 |
| Parakeet (loop, 1T) | — | 75.657 | — | 0.218 |
| NumPy (vectorized) | — | 485.098 | — | 0.522 |
| Numba (parallel) | — | 5.672 | — | 0.474 |
| Numba (1T) | — | 70.956 | — | 0.236 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.126 | — | 0.244 | — |
| Parakeet (NumPy) | 2.359 | 16.403 | 1.754 | 0.447 |
| Parakeet (comprehension) | 8.760 | 4.744 | 1.783 | 0.203 |
| PyTorch (torch.compile) | 0.415 | — | 1.195 | — |
| JAX (jit) | 0.476 | — | 1.422 | — |
| Parakeet (par operators) | — | 2.139 | — | 0.173 |
| Parakeet (loop, 1T) | — | 45.714 | — | 0.231 |
| NumPy (broadcast) | — | 742.017 | — | 0.763 |
| Numba (parallel) | — | 3.351 | — | 0.422 |
| PyTorch (broadcast) | — | 72.955 | — | 0.076 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.962 | 14.220 | 0.476 | 0.322 |
| Parakeet (par.parfor) | 24.434 | — | 0.317 | — |
| Parakeet (comprehension) | 0.763 | 16.473 | 0.322 | 0.347 |
| PyTorch (torch.compile) | 0.293 | — | 4.612 | — |
| JAX (jit) | 2.172 | — | 0.070 | — |
| Parakeet (par operators) | — | 9.530 | — | 0.258 |
| Parakeet (loop, 1T) | — | 87.738 | — | 0.379 |
| NumPy (slicing) | — | 23.459 | — | 0.024 |
| Numba (parallel) | — | 8.094 | — | 0.393 |
| PyTorch (conv2d) | — | 187.310 | — | 0.215 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.473 | — | 0.260 | — |
| JAX (associative_scan) | 0.877 | — | 1.462 | — |
| Parakeet (parallel scan) | — | 10.658 | — | 0.167 |
| Parakeet (SciPy lfilter) | — | 10.245 | — | 0.183 |
| Parakeet (1T) | — | 26.202 | — | 0.170 |
| SciPy (lfilter) | — | 52.885 | — | 0.055 |
| Numba (1T) | — | 19.003 | — | 0.125 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.084 | 12.405 | 0.745 | 0.427 |
| Parakeet (comprehension) | 4.085 | 12.182 | 0.673 | 0.415 |
| PyTorch (torch.compile) | 0.443 | — | 1.944 | — |
| JAX (jit) | 0.897 | — | 0.428 | — |
| Parakeet (loop, 1T) | — | 244.875 | — | 0.613 |
| NumPy (matmul + add.at) | — | 103.450 | — | 0.106 |
| Numba (parallel) | — | 10.662 | — | 2.303 |
| PyTorch (cdist + scatter) | — | 9.391 | — | 0.035 |
| scikit-learn (KMeans, 1 iter) | — | 45.270 | — | 0.075 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.9/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.847 | — | 0.639 |
| Parakeet (Myers, 1T) | — | 4.526 | — | 0.230 |
| Parakeet (naive DP, multicore) | — | 4.661 | — | 0.291 |
| edlib (C++ Myers) | — | 7.362 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.053 | — | 0.005 |
| Numba (parallel) | — | 0.843 | — | 2.666 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.686 | — | 1.361 | — |
| PyTorch (torch.compile float32) | 0.763 | — | 2.685 | — |
| Parakeet (tiled, multicore) | — | 44.648 | — | 1.972 |
| Parakeet (tiled, 1T) | — | 57.211 | — | 0.490 |
| Parakeet (naive loop, 1T) | — | 71.877 | — | 0.272 |
| RDKit (C++ BulkTanimoto) | — | 309.599 | — | 0.309 |
| Numba (parallel) | — | 3.620 | — | 0.891 |
| SciPy (cdist jaccard) | — | 7,866.978 | — | 7.900 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.995 | 8.138 | 0.801 | 0.076 |
| Parakeet (par.map, multicore) | — | 1.684 | — | 5.564 |
| Parakeet (comprehension, multicore) | — | 1.781 | — | 4.598 |
| Parakeet (naive loop, 1T) | — | 16.543 | — | 3.126 |
| NumPy (batched SVD) | — | 28.584 | — | 0.031 |
| Biotite (batched f32) | — | 27.657 | — | 0.029 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 33.896 | — | 0.456 | — |
| PyTorch (scatter_add) | 0.914 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 25.508 | — | 0.383 |
| Parakeet (scatter, 1T) | — | 25.088 | — | 0.275 |
| Parakeet (naive loop, 1T) | — | 20.970 | — | 0.275 |
| NumPy (6× bincount) | — | 40.948 | — | 0.043 |
| Numba (1T) | — | 8.446 | — | 0.326 |
| Numba (parallel) | — | 69.692 | — | 3.719 |
| PyTorch (scatter) | — | 16.193 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.277 | 1.347 | 0.620 | 0.409 |
| Parakeet (par.parfor) | 0.271 | 1.370 | 0.387 | 0.316 |
| Parakeet (NumPy) | 0.491 | 7.231 | 2.854 | 2.821 |
| PyTorch (torch.compile) | 0.097 | — | 2.557 | — |
| JAX (jit) | 0.281 | — | 0.411 | — |
| Parakeet (loop, 1T) | — | 10.526 | — | 0.323 |
| NumPy (broadcast) | — | 34.809 | — | 0.037 |
| Biotite (dihedral) | — | 45.693 | — | 0.045 |
| Numba (parallel) | — | 1.466 | — | 1.034 |
| PyTorch (vectorized) | — | 12.639 | — | 0.017 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.696 | — | 0.450 | — |
| Parakeet (filter_pairs) | 2.017 | — | 0.361 | — |
| PyTorch (cdist + nonzero) | 0.892 | — | 0.043 | — |
| Parakeet (cell list, multicore) | — | 2.014 | — | 0.882 |
| Parakeet (filtered comprehension) | — | 2.300 | — | 0.321 |
| Parakeet (par.filter_pairs) | — | 3.493 | — | 0.297 |
| Parakeet (loop, 1T) | — | 15.339 | — | 0.295 |
| SciPy (cKDTree.query_pairs) | — | 5.606 | — | 0.006 |
| Biotite (CellList) | — | 7.917 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 6.266 | — | 1.561 |
| SciPy (cdist full matrix) | — | 108.668 | — | 0.112 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.236 | 0.360 |
| Parakeet (traceback, multicore) | 1.485 | 0.635 |
| Parakeet (traceback, 1T) | 14.803 | 0.606 |
| Biopython (C PairwiseAligner) | 15.885 | 0.017 |
| Biotite (Cython align_optimal) | 24.748 | 0.026 |
| parasail (C SIMD) | 13.546 | 0.013 |
| Numba (parallel) | 1.490 | 1.992 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.749 | 0.626 |
| Parakeet (c, 1T) | 9.811 | 0.562 |
| minimap2 (mappy, multithreaded) | 94.276 | 0.103 |
| minimap2 (mappy, 1T) | 1,277.908 | 1.425 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 155.235 | 0.604 |
| Parakeet (read comprehension) | 167.470 | 0.796 |
| Parakeet (rolling loop, 1T) | 326.636 | 0.684 |
| Numba (parallel rolling) | 548.303 | 4.894 |
| Biotite (KmerAlphabet) | 5,860.376 | 11.431 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.955 | 0.919 |
| Parakeet (k-mer + EM, multicore) | 144.894 | 0.778 |
| Parakeet (rolling EC + EM, 1T) | 77.216 | 0.773 |
| salmon quant (C++ CLI, multithreaded) | 1,018.403 | 1.011 |
| minimap2 (mappy, multithreaded) + EM | 4,062.844 | 4.394 |
| Numba (parallel EC + EM) | 74.052 | 5.598 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.077 | 1.755 |
| Parakeet (1T) | 26.706 | 0.028 |
| Numba (parallel, 32T) | 13.347 | 14.086 |
| isovar (openvax Python) | 16,743.772 | 17.001 |
| Python (pure reference) | 2,575.271 | 2.554 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.9/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.536 | 0.451 |
| Parakeet (pandas, dense keys) | 3.851 | 0.817 |
| Parakeet (SeriesGroupBy .agg) | 3.057 | 0.527 |
| Parakeet (pandas, dynamic keys) | 45.440 | 0.690 |
| Parakeet (direct pd.DataFrame) | 49.854 | 0.048 |
| pandas (eager) | 16.881 | 0.024 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 44.475 | 0.584 |
| Parakeet (direct pd.DataFrame) | 58.065 | 0.064 |
| pandas (eager) | 16.970 | 0.034 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.848 | 0.785 |
| Parakeet (direct pd.DataFrame) | 15.634 | 0.015 |
| pandas (eager) | 6.462 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.967 | 0.272 |
| Parakeet (direct pd.DataFrame) | 5.464 | 0.006 |
| pandas (eager) | 3.757 | 0.006 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.970 | 0.417 |
| Parakeet (direct pd.Series) | 3.469 | 0.004 |
| pandas (eager) | 17.598 | 0.030 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 21.909 | 0.439 |
| Parakeet (direct pd.Series) | 6.767 | 0.021 |
| pandas (eager) | 21.394 | 0.025 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.394 | 0.360 |
| pandas (eager, object str) | 14.740 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 1.666 | 0.002 |
| pandas (eager, pyarrow str) | 14.829 | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 9.285 | 0.531 |
| Parakeet (direct pd.Series Float64) | 10.266 | 0.010 |
| pandas (eager) | 22.628 | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.674 | 0.309 |
| Parakeet (direct pd.DataFrame) | 6.638 | 0.007 |
| pandas (eager) | 20.331 | 0.026 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.378 | 0.179 |
| Python class + NumPy (eager) | 1.262 | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 1.923 | 0.149 |
| Parakeet (Alphabet LUT) | 0.894 | 0.145 |
| Parakeet (loop, 1T) | 1.019 | 0.125 |
| NumPy (broadcast) | 12.567 | 0.014 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.474 | 0.655 |
| Parakeet (comprehension) | 0.539 | 0.420 |
| Parakeet (par.* combinators) | 0.519 | 0.422 |
| Parakeet (par.map) | 0.519 | 0.425 |
| Parakeet (for loop) | 0.470 | 0.395 |
| Numba (parallel) | 0.295 | 1.310 |
| Faiss (IndexFlatL2) | 0.062 | 0.003 |
| SciPy (cKDTree) | 10.144 | 0.011 |
| scikit-learn (brute) | 1.213 | 0.023 |
| PyKeOps | 0.102 | 5.269 |
| PyTorch (cdist) | 0.331 | 0.015 |
| NumPy | 16.001 | 0.018 |
| JAX jit (blocked GEMM) | 0.540 | 0.218 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.139 | 0.458 |
| Parakeet (par.nn helpers) | 1.147 | 0.325 |
| Parakeet (comprehension) | 0.766 | 0.292 |
| Parakeet (par.* combinators) | 1.232 | 0.330 |
| Parakeet (for loop) | 3.139 | 0.319 |
| Numba (parallel) | 0.731 | 1.896 |
| PyKeOps | 0.188 | 5.397 |
| SciPy (cdist) | 1.490 | 0.009 |
| PyTorch (cdist) | 0.660 | 0.008 |
| NumPy | 17.251 | 0.018 |
| JAX jit (blocked GEMM) | 2.494 | 0.098 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.762 | 0.002 |
| Parakeet (comprehension) | 1.779 | 0.002 |
| Parakeet (par.* combinators) | 1.645 | 0.002 |
| Parakeet (par.map) | 1.571 | 0.002 |
| Parakeet (for loop) | 1.756 | 0.001 |
| Numba (parallel) | 4.347 | 0.004 |
| Faiss (IndexFlatL2) | 0.975 | 0.003 |
| SciPy (cKDTree) | 13.672 | 0.020 |
| scikit-learn (brute) | 20.367 | 0.019 |
| PyKeOps | 2.308 | 0.005 |
| PyTorch (cdist) | 1.739 | 0.017 |
| NumPy | 352.371 | 0.345 |
| JAX jit (blocked GEMM) | 4.996 | 0.101 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.748 | 0.005 |
| Parakeet (par.nn helpers) | 4.521 | 0.005 |
| Parakeet (comprehension) | 3.779 | 0.004 |
| Parakeet (par.* combinators) | 4.877 | 0.006 |
| Parakeet (for loop) | 22.367 | 0.020 |
| Numba (parallel) | 5.632 | 0.018 |
| PyKeOps | 4.783 | 0.007 |
| SciPy (cdist) | 89.940 | 0.100 |
| PyTorch (cdist) | 28.922 | 0.121 |
| NumPy | 415.071 | 0.395 |
| JAX jit (blocked GEMM) | 15.399 | 0.148 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.744 | 0.368 |
| Parakeet (par.nn helpers) | 2.484 | 0.349 |
| Parakeet (par.* combinators) | 11.997 | 1.046 |
| PyTorch SDPA | 0.414 | 0.005 |
| NumPy | 6.618 | 0.010 |
| JAX jit (causal SDPA) | 3.901 | 0.095 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.157 | 0.290 |
| Parakeet (par.nn helpers) | 2.205 | 0.304 |
| Parakeet (par.* combinators) | 29.820 | 0.290 |
| PyTorch (cross_entropy) | 0.502 | 0.004 |
| NumPy | 4.341 | 0.021 |
| JAX jit (blocked logsumexp) | 3.901 | 0.199 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.686 | 0.302 |
| Parakeet (comprehension) | 0.633 | 0.299 |
| Parakeet (NumPy broadcast) | 0.568 | 0.298 |
| Parakeet (for loop) | 0.681 | 0.292 |
| Numba (parallel) | 0.617 | 2.740 |
| Numba (serial) | 0.272 | 0.371 |
| PyTorch (scatter_add) | 0.459 | 0.001 |
| NumPy | 0.709 | 0.001 |
| JAX jit (segment sum) | 0.864 | 0.080 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.9 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`8d8871198ec5`](https://github.com/iskandr/parakeet/commit/8d8871198ec5175e8fa20884bf570cc03ca79c2f).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-oErRAwzYsU8WlqPIpjxlkq) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-WBtVnZfr2vr6paQaKxoMKk) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-Ns8unVvyXNOnYnuuXPpQK5) · [index_networks](https://modal.com/apps/iskandr/main/ap-RH1fmTNmhCWn1QQ3fcG0UO) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-dnvVF1DMGWfmuhPctt1Jil) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-Cq4ShRDTdU6wsMyK4Skq5s) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-bOaYcojnDlm3XfcBf8F7H9) · [nanogpt](https://modal.com/apps/iskandr/main/ap-NLLbNVQwVvPWmP4zhdwc7f) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-knx3282yZBAnZUh8xBZs2N)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-TrNZ9wDCCG6iBBhvelpnAn) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-ZVZaVBKisZMbr7HLvLk4fd) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-FW6vj89BX0yzsVuZJkxleQ) · [index_networks](https://modal.com/apps/iskandr/main/ap-rs8GLPUt3QUZAyf5LFp5MN) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-WqGhxsuMrFkptE5Gdk5XZq) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-aIbeIkpoVP8GuYdCfJ9qxg) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-YBGLloQFt0cDRBvkoV9vvO) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-wG8anIbsPmWN4FmTBwwf5X) · [nanogpt](https://modal.com/apps/iskandr/main/ap-g78whOFvSYuuhFzlKzIYli) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-77bqcrQoebeuUN8pGnrySH)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.9/benchmarks)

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
| Parakeet (planned) | 0.185 | 0.401 | 0.619 | 0.378 |
| Parakeet (source order) | 213.133 | 13.005 | 1.044 | 0.183 |
| JAX jit (factored) | 0.204 | 0.547 | 0.180 | 0.253 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.179 | 0.508 | 0.430 | 0.156 |
| Parakeet (source order) | 0.792 | 0.515 | 0.299 | 0.141 |
| JAX jit (factored) | 0.196 | 0.233 | 0.150 | 0.043 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.129 | 0.490 | 0.434 | 0.176 |
| Parakeet (source order) | 1.021 | 0.625 | 0.348 | 0.164 |
| JAX jit (factored) | 0.191 | 0.467 | 0.124 | 0.053 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.373 | 3.601 | 0.649 | 0.661 |
| JAX jit (sorted segment reductions) | 0.574 | 5.317 | 0.362 | 0.523 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.697 | 0.833 | 1.416 | 0.363 |
| JAX jit (rolling hyperplanes) | 3.237 | 1.508 | 0.245 | 0.247 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.874 | 2.037 | 0.323 | 0.635 |
| Parakeet (Arrow input) | 4.890 | 6.717 | 0.229 | 0.255 |
| pandas Categorical | — | 0.090 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.162 | 1.297 | 0.185 | 0.257 |
| JAX jit (static dictionary) | 0.188 | 0.545 | 0.078 | 0.134 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.411 | 1.033 | 0.458 | 0.477 |
| JAX jit (packed gather) | 0.365 | 0.898 | 0.195 | 0.132 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

<!-- end measurements -->
