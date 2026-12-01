# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.3 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.3) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.211 | 434.142 | 0.718 | 1.147 |
| Parakeet (comprehension) | 30.155 | 461.747 | 0.604 | 0.838 |
| Parakeet (par.* combinators) | 32.391 | 462.601 | 0.599 | 0.838 |
| Parakeet (par.map) | 30.162 | 449.078 | 0.243 | 0.873 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.258 | — | 0.261 | — |
| torch.compile | 17.306 | — | 5.424 | — |
| torch.compile (broadcast) | 73.449 | — | 6.694 | — |
| JAX jit | 130.325 | — | 0.361 | — |
| JAX jit (blocked GEMM) | 28.182 | 825.263 | 1.999 | 1.390 |
| Faiss (IndexFlatL2) | 16.068 | 1,631.494 | 0.098 | 1.488 |
| PyKeOps | 42.569 | 1,249.355 | 0.173 | 6.479 |
| Numba (parallel) | — | 1,721.637 | — | 2.895 |
| SciPy (cKDTree) | — | 2,904.088 | — | 3.092 |
| scikit-learn (brute) | — | 10,223.314 | — | 10.248 |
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
| Parakeet (NumPy style) · untiled | 7.856 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.131 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.868 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.142 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.178 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.194 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.187 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.199 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.342 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.427 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.345 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.428 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.041 | 1,928.296 | 1.932 | 2.455 |
| Parakeet (par.nn helpers) | 68.087 | 1,935.862 | 0.347 | 2.219 |
| Parakeet (comprehension) | 67.669 | 1,516.108 | 1.021 | 1.852 |
| Parakeet (par.* combinators) | 68.102 | 1,947.353 | 0.338 | 2.284 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.631 | — | 0.089 | — |
| torch.compile | 34.344 | — | 3.576 | — |
| torch.compile (broadcast) | 90.726 | — | 2.892 | — |
| JAX jit | 148.598 | — | 8.497 | — |
| JAX jit (blocked GEMM) | 48.886 | 5,055.035 | 1.589 | 6.973 |
| PyKeOps | 46.356 | 2,354.418 | 0.137 | 7.418 |
| Numba (parallel) | — | 2,417.844 | — | 4.358 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.948 | 3,012.119 | 2.385 | 3.295 |
| Parakeet (par.nn helpers) | 27.708 | 2,925.287 | 0.360 | 3.264 |
| Parakeet (par.* combinators) | 47.010 | 5,709.304 | 3.007 | 6.767 |
| CuPy | 122.911 | — | 4.906 | — |
| PyTorch SDPA | 12.445 | 261.561 | 0.087 | 0.257 |
| torch.compile | 12.541 | — | 0.119 | — |
| JAX jit | 22.255 | — | 3.608 | — |
| JAX jit (causal SDPA) | 22.518 | 2,198.779 | 0.571 | 2.138 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 15.073 | 15.897 | 0.422 | 0.405 |
| Parakeet (comprehension) | 13.453 | 22.271 | 0.382 | 0.298 |
| Parakeet (NumPy broadcast) | 13.416 | 20.410 | 0.284 | 0.298 |
| Parakeet (for loop) | 13.415 | 18.308 | 0.322 | 0.294 |
| CuPy | 26.347 | — | 0.903 | — |
| PyTorch (scatter_add) | 26.337 | 65.953 | 0.068 | 0.079 |
| torch.compile | 13.236 | — | 0.867 | — |
| JAX jit | 16.299 | — | 0.174 | — |
| JAX jit (segment sum) | 25.243 | 58.428 | 0.163 | 0.138 |
| Numba (parallel) | — | 14.027 | — | 2.527 |
| Numba (serial) | — | 43.618 | — | 0.419 |
| NumPy | — | 112.793 | — | 0.116 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.688 | 0.889 |
| Parakeet (pure BFS, multicore) | 13.512 | 0.938 |
| Parakeet (BFS->DFS, 1T) | 28.559 | 1.125 |
| Parakeet (BFS->DFS, multicore) | 13.331 | 1.124 |
| scikit-learn (HistGB) | 69.962 | 0.133 |
| LightGBM (1 tree) | 4.827 | 0.036 |
| XGBoost (hist, 1 tree) | 3.247 | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.854 | 0.011 |
| Parakeet (pure BFS, multicore) | 7.324 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 10.899 | 0.013 |
| Parakeet (BFS->DFS, multicore) | 7.224 | 0.007 |
| scikit-learn (HistGB) | 56.194 | 0.077 |
| LightGBM (1 tree) | 6.920 | 0.027 |
| XGBoost (hist, 1 tree) | 3.308 | 0.048 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.549 | 10,679.551 | 1.556 | 9.751 |
| Parakeet (par.nn helpers) | 37.567 | 9,052.561 | 0.254 | 9.122 |
| Parakeet (par.* combinators) | Unsupported | 123,412.632 | — | 121.289 |
| CuPy | 75.021 | — | 0.618 | — |
| PyTorch (cross_entropy) | 19.367 | 811.166 | 0.022 | 0.924 |
| torch.compile | 11.612 | — | 1.640 | — |
| JAX jit | 15.579 | — | 5.191 | — |
| JAX jit (blocked logsumexp) | 21.784 | 1,887.203 | 1.371 | 2.188 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.183 | 31.500 | 0.544 | 0.168 | 0 | 0 | — |
| Parakeet functional FP32 | 4.476 | 44.456 | 12.018 | 11.060 | 1e-07 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.466 | — | 8.750 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.187 | — | 10.946 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.312 | 17.695 | 13.109 | 23.576 | 5.9e-08 | 1e-07 | — |
| torch.compile TF32 | 2.316 | — | 4.433 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.360 | — | 7.836 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 1.763 | 32.626 | 38.696 | 1.464 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.328 | — | 13.303 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.472 | 29.698 | 9.466 | 0.815 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.191 | — | 5.457 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 41.629 | — | 10.632 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.431 | 185.620 | 0.023 | 0.524 | 0 | 0 | — |
| Parakeet functional FP32 | 24.731 | 303.974 | 20.338 | 26.525 | 2.1e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.230 | — | 15.802 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 9.721 | — | 21.291 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.330 | 130.665 | 13.971 | 17.839 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.823 | — | 10.723 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.942 | — | 10.313 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.003 | 260.677 | 54.423 | 1.209 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.465 | — | 18.101 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.345 | 248.455 | 15.936 | 1.129 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 3.790 | — | 7.207 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 304.406 | — | 25.547 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.093 | 978.763 | 0.061 | 1.851 | 0 | 0 | — |
| Parakeet functional FP32 | 107.337 | 1,465.931 | 42.518 | 55.444 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.891 | — | 34.934 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 36.067 | — | 45.819 | — | 8.2e-05 (5 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.890 | 613.098 | 21.932 | 31.114 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.300 | — | 18.959 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.905 | — | 0.030 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 43.719 | 1,112.780 | 51.088 | 2.361 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.040 | — | 20.223 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 42.825 | 1,150.239 | 16.999 | 2.295 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.333 | — | 8.549 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,585.927 | — | 53.466 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.3/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.555 | 0.734 |
| Parakeet TF32 PTX | 11.901 | 34.009 |
| Parakeet TF32 NVRTC | 9.376 | 28.501 |
| Parakeet TF32 nvcc | 9.477 | 28.256 |
| torch.compile FP32 | 8.263 | 14.512 |
| torch.compile TF32 | 3.893 | 8.500 |
| torch.compile SDPA TF32 | 4.012 | 7.822 |
| JAX jit FP32 | 11.634 | 49.317 |
| JAX jit TF32 | 5.973 | 16.195 |
| JAX tuned (QKV + SDPA) FP32 | 9.942 | 15.200 |
| JAX tuned (QKV + SDPA) TF32 | 5.035 | 6.515 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.280 | 1,551.955 | 0.404 | 3.137 |
| Parakeet (2D comprehension) | 24.932 | 1,430.591 | 0.283 | 1.669 |
| PyTorch (CUDA eager) | 301.923 | — | 0.372 | — |
| PyTorch (CUDA torch.compile) | 16.261 | — | 77.276 | — |
| JAX (CUDA jit) | 21.661 | — | 4.552 | — |
| Numba (parallel) | — | 1,026.577 | — | 1.898 |
| PyTorch (shifted stencil) | — | 15,226.394 | — | 15.778 |
| JAX (jit shifted stencil) | — | 2,179.169 | — | 3.184 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 49.079 | 823.936 | 1.609 | 1.369 |
| Parakeet (online parfor, O(N) mem) | 1,171.766 | 1,356.559 | 1.449 | 1.585 |
| PyTorch (CUDA eager) | 46.605 | — | 0.268 | — |
| PyTorch (CUDA torch.compile) | 18.167 | — | 18.670 | — |
| JAX (CUDA jit) | 12.262 | — | 4.118 | — |
| SciPy (cdist + logsumexp) | — | 23,287.261 | — | 23.419 |
| Numba (parallel online) | — | 1,196.701 | — | 3.203 |
| PyTorch (cdist + logsumexp) | — | 2,678.736 | — | 2.716 |
| JAX (jit + logsumexp) | — | 1,599.158 | — | 1.395 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.895 | 635.100 | 0.235 | 0.847 |
| Parakeet (NumPy vectorized) | 10.557 | 638.496 | 0.422 | 1.093 |
| PyTorch (CUDA eager) | 871.160 | — | 0.872 | — |
| JAX (CUDA jit) | 34.602 | — | 0.149 | — |
| NumPy (vectorized RK4) | — | 31,864.598 | — | 32.167 |
| Numba (parallel) | — | 650.940 | — | 1.271 |
| PyTorch (vectorized RK4) | — | 8,683.609 | — | 10.488 |
| JAX (jit + fori_loop) | — | 5,550.357 | — | 5.167 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 826.091 | 974.652 | 1.033 | 1.278 |
| Parakeet (par.value_and_grad) | 72.917 | 3,206.529 | 0.670 | 3.454 |
| Parakeet (closed-form grad) | 70.544 | 3,076.217 | 0.670 | 3.355 |
| PyTorch (CUDA autograd) | 35.161 | — | 0.091 | — |
| JAX (CUDA jit + value_and_grad) | 31.219 | — | 0.336 | — |
| NumPy (vectorized GD) | — | 2,749.008 | — | 2.931 |
| Numba (parallel) | — | 1,166.725 | — | 2.579 |
| PyTorch (autograd GD) | — | 6,852.796 | — | 7.414 |
| JAX (jit + value_and_grad) | — | 5,054.792 | — | 4.971 |
| scikit-learn (L-BFGS solver) | — | 551.491 | — | 0.555 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 19.583 | 0.618 |
| Parakeet (comprehension) | 18.284 | 0.310 |
| Parakeet (loop, 1T) | 19.140 | 0.307 |
| SciPy (scipy.sparse CSR) | 56.905 | 0.058 |
| Numba (parallel) | 36.277 | 1.133 |
| PyTorch (sparse CSR mm) | 26.648 | 0.068 |
| JAX (jit segment_sum) | 156.449 | 0.416 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 1.755 | 0.266 |
| Parakeet (loop, 1T) | 28.419 | 0.246 |
| Numba (parallel) | 2.276 | 1.082 |
| NumPy (anti-diagonal batched) | 1,054.900 | 1.099 |
| PyTorch (anti-diagonal batched) | 155.869 | 0.151 |
| JAX (vmap + lax.scan) | 57.016 | 0.417 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 2.903 | 0.299 |
| NumPy (batched vectorized) | 368.816 | 0.375 |
| Numba (parallel) | 3.900 | 1.701 |
| PyTorch (batched vectorized) | 50.594 | 0.074 |
| JAX (jit + lax.scan) | 34.195 | 0.236 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.463 | 14.745 | 0.303 | 2.330 |
| Parakeet (par.map) | 0.456 | — | 0.234 | — |
| Parakeet (comprehension) | 0.456 | 12.371 | 0.226 | 0.220 |
| PyTorch (torch.compile) | 0.127 | — | 2.232 | — |
| PyTorch (eager) | 0.655 | — | 0.054 | — |
| JAX (jit) | 0.303 | — | 0.145 | — |
| Parakeet (par operators) | — | 11.990 | — | 0.231 |
| Parakeet (loop, 1T) | — | 12.987 | — | 0.220 |
| NumPy (broadcast) | — | 156.510 | — | 0.174 |
| Numba (parallel) | — | 4.431 | — | 1.030 |
| Numba (1T) | — | 86.597 | — | 0.349 |
| PyTorch (CPU) | — | 111.083 | — | 0.122 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.191 | — | 0.215 | — |
| Parakeet (comprehension) | 0.201 | 3.913 | 0.229 | 0.205 |
| JAX (jit) | 4.239 | — | 0.090 | — |
| Parakeet (par operators) | — | 3.764 | — | 0.250 |
| Parakeet (loop, 1T) | — | 93.920 | — | 0.290 |
| NumPy (vectorized) | — | 1,190.998 | — | 1.220 |
| Numba (parallel) | — | 7.043 | — | 0.706 |
| Numba (1T) | — | 85.569 | — | 0.302 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.100 | — | 0.224 | — |
| Parakeet (NumPy) | 2.341 | 22.458 | 1.577 | 0.547 |
| Parakeet (comprehension) | Unsupported | 3.671 | — | 0.269 |
| PyTorch (torch.compile) | 0.412 | — | 0.976 | — |
| JAX (jit) | 0.430 | — | 1.630 | — |
| Parakeet (par operators) | — | 2.741 | — | 0.236 |
| Parakeet (loop, 1T) | — | 59.003 | — | 0.319 |
| NumPy (broadcast) | — | 1,029.769 | — | 1.017 |
| Numba (parallel) | — | 3.719 | — | 0.573 |
| PyTorch (broadcast) | — | 108.009 | — | 0.107 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.929 | 16.985 | 0.411 | 0.421 |
| Parakeet (par.parfor) | 24.675 | — | 0.276 | — |
| Parakeet (comprehension) | 0.715 | 19.698 | 0.281 | 0.351 |
| PyTorch (torch.compile) | 0.277 | — | 2.561 | — |
| JAX (jit) | 2.082 | — | 0.057 | — |
| Parakeet (par operators) | — | 8.898 | — | 0.301 |
| Parakeet (loop, 1T) | — | 64.821 | — | 0.350 |
| NumPy (slicing) | — | 28.655 | — | 0.052 |
| Numba (parallel) | — | 9.154 | — | 0.577 |
| PyTorch (conv2d) | — | 86.716 | — | 0.111 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.478 | — | 0.229 | — |
| JAX (associative_scan) | 0.797 | — | 1.297 | — |
| Parakeet (parallel scan) | — | 19.413 | — | 0.249 |
| Parakeet (SciPy lfilter) | — | 20.012 | — | 0.252 |
| Parakeet (1T) | — | 34.902 | — | 0.235 |
| SciPy (lfilter) | — | 68.849 | — | 0.069 |
| Numba (1T) | — | 26.139 | — | 0.172 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.075 | 12.726 | 0.658 | 0.527 |
| Parakeet (comprehension) | 4.082 | 13.003 | 0.584 | 0.533 |
| PyTorch (torch.compile) | 0.358 | — | 1.451 | — |
| JAX (jit) | 0.820 | — | 0.405 | — |
| Parakeet (loop, 1T) | — | 315.646 | — | 0.577 |
| NumPy (matmul + add.at) | — | 144.543 | — | 0.159 |
| Numba (parallel) | — | 12.988 | — | 3.422 |
| PyTorch (cdist + scatter) | — | 15.951 | — | 0.046 |
| scikit-learn (KMeans, 1 iter) | — | 53.691 | — | 0.104 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.3/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.857 | — | 0.631 |
| Parakeet (Myers, 1T) | — | 4.963 | — | 0.240 |
| Parakeet (naive DP, multicore) | — | 4.548 | — | 0.267 |
| edlib (C++ Myers) | — | 7.429 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.024 | — | 0.005 |
| Numba (parallel) | — | 0.978 | — | 2.506 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.640 | — | 1.208 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 2.082 | — |
| Parakeet (tiled, multicore) | — | 41.616 | — | 2.031 |
| Parakeet (tiled, 1T) | — | 56.242 | — | 0.491 |
| Parakeet (naive loop, 1T) | — | 70.360 | — | 0.272 |
| RDKit (C++ BulkTanimoto) | — | 307.159 | — | 0.311 |
| Numba (parallel) | — | 3.966 | — | 0.861 |
| SciPy (cdist jaccard) | — | 7,816.195 | — | 7.841 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.765 | 8.902 | 0.672 | 0.055 |
| Parakeet (par.map, multicore) | — | 1.443 | — | 5.058 |
| Parakeet (comprehension, multicore) | — | 1.356 | — | 4.005 |
| Parakeet (naive loop, 1T) | — | 15.530 | — | 2.533 |
| NumPy (batched SVD) | — | 27.387 | — | 0.028 |
| Biotite (batched f32) | — | 26.649 | — | 0.027 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 16.371 | — | 0.401 | — |
| PyTorch (scatter_add) | 0.845 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 25.518 | — | 0.353 |
| Parakeet (scatter, 1T) | — | 23.486 | — | 0.238 |
| Parakeet (naive loop, 1T) | — | 19.689 | — | 0.250 |
| NumPy (6× bincount) | — | 32.803 | — | 0.037 |
| Numba (1T) | — | 7.698 | — | 0.291 |
| Numba (parallel) | — | 86.315 | — | 3.568 |
| PyTorch (scatter) | — | 31.016 | — | 0.031 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | Unsupported | 1.311 | — | 0.390 |
| Parakeet (par.parfor) | 0.195 | 1.270 | 0.339 | 0.301 |
| Parakeet (NumPy) | 0.446 | 7.114 | 2.410 | 2.498 |
| PyTorch (torch.compile) | 0.078 | — | 1.764 | — |
| JAX (jit) | 0.263 | — | 0.321 | — |
| Parakeet (loop, 1T) | — | 10.451 | — | 0.305 |
| NumPy (broadcast) | — | 32.678 | — | 0.038 |
| Biotite (dihedral) | — | 48.583 | — | 0.048 |
| Numba (parallel) | — | 1.557 | — | 0.987 |
| PyTorch (vectorized) | — | 13.470 | — | 0.028 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.682 | — | 0.391 | — |
| Parakeet (filter_pairs) | 1.980 | — | 0.318 | — |
| PyTorch (cdist + nonzero) | 0.833 | — | 0.032 | — |
| Parakeet (cell list, multicore) | — | 1.680 | — | 0.829 |
| Parakeet (filtered comprehension) | — | 2.137 | — | 0.355 |
| Parakeet (par.filter_pairs) | — | 3.175 | — | 0.290 |
| Parakeet (loop, 1T) | — | 15.436 | — | 0.292 |
| SciPy (cKDTree.query_pairs) | — | 5.628 | — | 0.006 |
| Biotite (CellList) | — | 8.193 | — | 0.014 |
| Numba (parallel O(N^2)) | — | 4.922 | — | 1.498 |
| SciPy (cdist full matrix) | — | 113.171 | — | 0.117 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.206 | 0.344 |
| Parakeet (traceback, multicore) | 1.370 | 0.616 |
| Parakeet (traceback, 1T) | 14.764 | 0.582 |
| Biopython (C PairwiseAligner) | 15.480 | 0.017 |
| Biotite (Cython align_optimal) | 24.437 | 0.025 |
| parasail (C SIMD) | 13.562 | 0.013 |
| Numba (parallel) | 1.612 | 1.421 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.750 | 0.601 |
| Parakeet (c, 1T) | 9.871 | 0.548 |
| minimap2 (mappy, multithreaded) | 101.977 | 0.100 |
| minimap2 (mappy, 1T) | 1,259.609 | 1.413 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 172.476 | 0.620 |
| Parakeet (read comprehension) | 187.730 | 0.717 |
| Parakeet (rolling loop, 1T) | 262.916 | 0.687 |
| Numba (parallel rolling) | 554.529 | 4.231 |
| Biotite (KmerAlphabet) | 6,194.725 | 10.171 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.171 | 0.814 |
| Parakeet (k-mer + EM, multicore) | 139.279 | 0.741 |
| Parakeet (rolling EC + EM, 1T) | 77.571 | 0.754 |
| salmon quant (C++ CLI, multithreaded) | 1,035.078 | 1.056 |
| minimap2 (mappy, multithreaded) + EM | 3,905.116 | 4.019 |
| Numba (parallel EC + EM) | 71.812 | 5.217 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.997 | 1.754 |
| Parakeet (1T) | 24.924 | 0.029 |
| Numba (parallel, 32T) | 12.339 | 13.514 |
| isovar (openvax Python) | 15,969.337 | 16.102 |
| Python (pure reference) | 2,448.414 | 2.499 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.3/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.878 | 0.615 |
| Parakeet (pandas, dense keys) | 3.268 | 1.002 |
| Parakeet (SeriesGroupBy .agg) | 3.325 | 0.697 |
| Parakeet (pandas, dynamic keys) | 49.387 | 0.953 |
| Parakeet (direct pd.DataFrame) | 48.709 | 0.120 |
| pandas (eager) | 12.877 | 0.019 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 58.925 | 0.801 |
| Parakeet (direct pd.DataFrame) | 96.444 | 0.095 |
| pandas (eager) | 17.590 | 0.028 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.000 | 0.996 |
| Parakeet (direct pd.DataFrame) | 19.026 | 0.021 |
| pandas (eager) | 8.505 | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.522 | 0.356 |
| Parakeet (direct pd.DataFrame) | 7.367 | 0.006 |
| pandas (eager) | 5.222 | 0.008 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.307 | 0.576 |
| Parakeet (direct pd.Series) | 4.590 | 0.005 |
| pandas (eager) | 21.611 | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 30.138 | 0.582 |
| Parakeet (direct pd.Series) | 9.137 | 0.035 |
| pandas (eager) | 27.248 | 0.045 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.756 | 0.521 |
| pandas (eager, object str) | 19.381 | 0.026 |
| Parakeet (direct pd.Series Arrow) | 2.256 | 0.003 |
| pandas (eager, pyarrow str) | 19.258 | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.495 | 0.732 |
| Parakeet (direct pd.Series Float64) | 11.799 | 0.011 |
| pandas (eager) | 27.683 | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.641 | 0.427 |
| Parakeet (direct pd.DataFrame) | 9.250 | 0.010 |
| pandas (eager) | 26.227 | 0.032 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.593 | 0.237 |
| Python class + NumPy (eager) | 1.485 | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.375 | 0.197 |
| Parakeet (Alphabet LUT) | 0.913 | 0.193 |
| Parakeet (loop, 1T) | 2.983 | 0.152 |
| NumPy (broadcast) | 19.921 | 0.018 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.445 | 0.640 |
| Parakeet (comprehension) | 0.465 | 0.395 |
| Parakeet (par.* combinators) | 0.468 | 0.405 |
| Parakeet (par.map) | 0.456 | 0.397 |
| Parakeet (for loop) | 0.443 | 0.392 |
| Numba (parallel) | 0.323 | 1.114 |
| Faiss (IndexFlatL2) | 0.066 | 0.004 |
| SciPy (cKDTree) | 8.185 | 0.009 |
| scikit-learn (brute) | 1.158 | 0.023 |
| PyKeOps | 0.087 | 5.023 |
| PyTorch (cdist) | 0.359 | 0.013 |
| NumPy | 15.280 | 0.018 |
| JAX jit (blocked GEMM) | 0.727 | 0.223 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.094 | 0.508 |
| Parakeet (par.nn helpers) | 1.092 | 0.423 |
| Parakeet (comprehension) | 0.775 | 0.375 |
| Parakeet (par.* combinators) | 1.081 | 0.354 |
| Parakeet (for loop) | 3.015 | 0.360 |
| Numba (parallel) | 0.619 | 1.896 |
| PyKeOps | 5.995 | 5.041 |
| SciPy (cdist) | 1.333 | 0.007 |
| PyTorch (cdist) | 0.667 | 0.007 |
| NumPy | 17.414 | 0.016 |
| JAX jit (blocked GEMM) | 2.073 | 0.090 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.528 | 0.003 |
| Parakeet (comprehension) | 1.573 | 0.002 |
| Parakeet (par.* combinators) | 1.626 | 0.002 |
| Parakeet (par.map) | 1.589 | 0.002 |
| Parakeet (for loop) | 1.498 | 0.001 |
| Numba (parallel) | 4.233 | 0.004 |
| Faiss (IndexFlatL2) | 1.063 | 0.003 |
| SciPy (cKDTree) | 13.202 | 0.019 |
| scikit-learn (brute) | 19.150 | 0.019 |
| PyKeOps | 2.341 | 0.005 |
| PyTorch (cdist) | 1.399 | 0.016 |
| NumPy | 341.852 | 0.325 |
| JAX jit (blocked GEMM) | 4.879 | 0.087 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.628 | 0.005 |
| Parakeet (par.nn helpers) | 4.645 | 0.004 |
| Parakeet (comprehension) | 3.672 | 0.004 |
| Parakeet (par.* combinators) | 4.402 | 0.005 |
| Parakeet (for loop) | 21.259 | 0.020 |
| Numba (parallel) | 5.345 | 0.006 |
| PyKeOps | 4.409 | 0.007 |
| SciPy (cdist) | 95.677 | 0.098 |
| PyTorch (cdist) | 4.301 | 0.127 |
| NumPy | 381.291 | 0.431 |
| JAX jit (blocked GEMM) | 12.114 | 0.124 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.004 | 0.322 |
| Parakeet (par.nn helpers) | 2.099 | 0.330 |
| Parakeet (par.* combinators) | 9.680 | 1.023 |
| PyTorch SDPA | 0.466 | 0.003 |
| NumPy | 6.006 | 0.034 |
| JAX jit (causal SDPA) | 2.724 | 0.097 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.023 | 0.323 |
| Parakeet (par.nn helpers) | 2.336 | 0.320 |
| Parakeet (par.* combinators) | 17.095 | 0.283 |
| PyTorch (cross_entropy) | 0.402 | 0.004 |
| NumPy | 3.273 | 0.016 |
| JAX jit (blocked logsumexp) | 4.322 | 0.158 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.627 | 0.300 |
| Parakeet (comprehension) | 0.658 | 0.300 |
| Parakeet (NumPy broadcast) | 0.643 | 0.322 |
| Parakeet (for loop) | 0.586 | 0.309 |
| Numba (parallel) | 0.547 | 2.769 |
| Numba (serial) | 0.290 | 0.379 |
| PyTorch (scatter_add) | 0.472 | 0.001 |
| NumPy | 0.774 | 0.002 |
| JAX jit (segment sum) | 0.985 | 0.084 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.3 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`50e001a3f788`](https://github.com/iskandr/parakeet/commit/50e001a3f788cd74a45b97453e8562e5501648e9).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-ZdPMIlJO6f373q9yC8jRkt) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-R9dTt70wrWyHaZqi9RjwOq) · [index_networks](https://modal.com/apps/iskandr/main/ap-2ai7PsN53AAStQDh8ZVe4S) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-JIJd6lNlaUybtLkAwpPppv) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-jtWDcUzXeWtVaRtjq5ctFp) · [nanogpt](https://modal.com/apps/iskandr/main/ap-ZEljGxh2oOrh6kvpU3AUEL)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-vvczKmXuCfwrgqX9CVFSYz) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-4vQVoEtvWU3cnJ7lezxOAx) · [index_networks](https://modal.com/apps/iskandr/main/ap-3AwltQToifS1edXCDcVsJM) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-14IlvyEwqVVUOK5lirvHBY) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-rU3eds5IPml9eribh2IPqN) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-gMAVydRGMRU9oJGTKscaGq) · [nanogpt](https://modal.com/apps/iskandr/main/ap-10RjxEJizsMjj0UzeCU9lH)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.3/benchmarks)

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
| Parakeet (planned) | 0.192 | 0.845 | 0.639 | 0.641 |
| Parakeet (source order) | 213.760 | 28.401 | 1.078 | 0.248 |
| JAX jit (factored) | 0.207 | 0.633 | 0.182 | 0.293 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.168 | 0.534 | 0.435 | 0.202 |
| Parakeet (source order) | 0.796 | 0.445 | 0.307 | 0.200 |
| JAX jit (factored) | 0.092 | 0.194 | 0.149 | 0.085 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.130 | 0.533 | 0.444 | 0.270 |
| Parakeet (source order) | 1.020 | 1.002 | 0.343 | 0.214 |
| JAX jit (factored) | 0.179 | 0.644 | 0.116 | 0.084 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.362 | 3.576 | 0.636 | 0.684 |
| JAX jit (sorted segment reductions) | 0.544 | 5.766 | 0.382 | 0.562 |

<!-- end measurements -->
