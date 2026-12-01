# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.5 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.5) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.440 | 421.973 | 0.999 | 1.117 |
| Parakeet (comprehension) | 30.367 | 457.995 | 0.837 | 0.829 |
| Parakeet (par.* combinators) | 32.673 | 416.176 | 0.848 | 0.828 |
| Parakeet (par.map) | 30.350 | 429.168 | 0.325 | 0.822 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.966 | — | 0.325 | — |
| torch.compile | 18.321 | — | 9.485 | — |
| torch.compile (broadcast) | 75.225 | — | 7.208 | — |
| JAX jit | 130.492 | — | 0.448 | — |
| JAX jit (blocked GEMM) | 24.757 | 706.987 | 2.788 | 0.994 |
| Faiss (IndexFlatL2) | 18.314 | 1,319.090 | 0.132 | 1.450 |
| PyKeOps | 43.121 | 1,204.059 | 0.223 | 6.325 |
| Numba (parallel) | — | 1,592.644 | — | 2.817 |
| SciPy (cKDTree) | — | 2,668.117 | — | 2.843 |
| scikit-learn (brute) | — | 10,235.597 | — | 10.219 |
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
| Parakeet (NumPy style) · untiled | 6.529 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.264 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.359 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.278 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.375 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.368 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.400 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.425 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.503 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.690 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.461 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.588 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.536 | 1,927.054 | 2.741 | 2.430 |
| Parakeet (par.nn helpers) | 68.547 | 1,921.000 | 0.441 | 2.237 |
| Parakeet (comprehension) | 68.203 | 1,451.257 | 1.485 | 1.674 |
| Parakeet (par.* combinators) | 68.583 | 1,919.795 | 0.465 | 2.306 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.219 | — | 0.099 | — |
| torch.compile | 35.302 | — | 5.155 | — |
| torch.compile (broadcast) | 92.570 | — | 3.995 | — |
| JAX jit | 148.734 | — | 9.673 | — |
| JAX jit (blocked GEMM) | 49.283 | 3,833.552 | 2.392 | 5.967 |
| PyKeOps | 46.974 | 2,444.123 | 0.177 | 7.516 |
| Numba (parallel) | — | 2,523.464 | — | 4.311 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.119 | 2,990.523 | 3.454 | 3.209 |
| Parakeet (par.nn helpers) | 28.308 | 2,886.772 | 0.489 | 3.288 |
| Parakeet (par.* combinators) | 47.133 | 5,593.304 | 4.258 | 6.739 |
| CuPy | 123.299 | — | 7.201 | — |
| PyTorch SDPA | 13.167 | 223.967 | 0.089 | 0.245 |
| torch.compile | 13.223 | — | 0.177 | — |
| JAX jit | 22.677 | — | 4.336 | — |
| JAX jit (causal SDPA) | 22.636 | 1,993.510 | 0.718 | 1.991 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.673 | 18.571 | 0.603 | 0.340 |
| Parakeet (comprehension) | 13.611 | 24.104 | 0.527 | 0.299 |
| Parakeet (NumPy broadcast) | 13.618 | 26.391 | 0.391 | 0.304 |
| Parakeet (for loop) | 13.618 | 26.662 | 0.443 | 0.295 |
| CuPy | 26.494 | — | 1.264 | — |
| PyTorch (scatter_add) | 26.475 | 74.343 | 0.094 | 0.088 |
| torch.compile | 13.441 | — | 1.265 | — |
| JAX jit | 13.440 | — | 0.228 | — |
| JAX jit (segment sum) | 25.733 | 64.570 | 0.210 | 0.146 |
| Numba (parallel) | — | 26.191 | — | 2.359 |
| Numba (serial) | — | 51.308 | — | 0.412 |
| NumPy | — | 129.251 | — | 0.131 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.879 | 0.868 |
| Parakeet (pure BFS, multicore) | 11.994 | 1.085 |
| Parakeet (BFS->DFS, 1T) | 26.940 | 1.180 |
| Parakeet (BFS->DFS, multicore) | 13.002 | 1.219 |
| scikit-learn (HistGB) | 65.947 | 0.107 |
| LightGBM (1 tree) | 4.398 | 0.038 |
| XGBoost (hist, 1 tree) | 3.231 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.826 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.622 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 10.359 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.460 | 0.007 |
| scikit-learn (HistGB) | 53.457 | 0.068 |
| LightGBM (1 tree) | 6.252 | 0.028 |
| XGBoost (hist, 1 tree) | 3.703 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.813 | 7,863.704 | 2.268 | 8.360 |
| Parakeet (par.nn helpers) | 37.936 | 8,649.773 | 0.332 | 9.897 |
| Parakeet (par.* combinators) | 87.677 | 141,847.020 | 2.271 | 143.217 |
| CuPy | 75.239 | — | 0.849 | — |
| PyTorch (cross_entropy) | 19.873 | 743.546 | 0.023 | 0.870 |
| torch.compile | 12.768 | — | 2.458 | — |
| JAX jit | 15.387 | — | 5.290 | — |
| JAX jit (blocked logsumexp) | 22.904 | 1,600.617 | 1.773 | 1.896 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.874 | 42.749 | 0.484 | 0.210 | 0 | 0 | — |
| Parakeet functional FP32 | 4.713 | 35.717 | 10.927 | 11.428 | 8.7e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.171 | — | 7.643 | — | 7.7e-05 | — | 96 |
| Parakeet nn.Module TF32 | 3.908 | — | 10.169 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.034 | 13.573 | 11.241 | 25.191 | 3.4e-08 | 1e-07 | — |
| torch.compile TF32 | 2.154 | — | 3.855 | — | 7.4e-05 | — | — |
| torch.compile SDPA TF32 | 2.277 | — | 7.286 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 2.166 | 28.760 | 32.035 | 1.565 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.914 | — | 11.526 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.716 | 30.211 | 7.996 | 0.725 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.416 | — | 4.295 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 42.701 | — | 10.513 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 12.033 | 182.423 | 0.019 | 0.528 | 0 | 0 | — |
| Parakeet functional FP32 | 24.628 | 291.183 | 18.719 | 27.119 | 2.2e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.704 | — | 14.966 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.171 | — | 20.460 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.369 | 154.366 | 12.401 | 19.868 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.686 | — | 9.508 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.592 | — | 9.460 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.925 | 260.177 | 42.442 | 1.398 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.799 | — | 15.104 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.780 | 268.650 | 12.973 | 1.268 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.405 | — | 6.012 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 344.122 | — | 27.231 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.955 | 1,062.173 | 0.063 | 1.907 | 0 | 0 | — |
| Parakeet functional FP32 | 107.007 | 1,696.042 | 38.176 | 57.439 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 30.702 | — | 34.669 | — | 8.1e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 34.017 | — | 41.811 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 44.930 | 684.861 | 19.722 | 32.670 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.822 | — | 17.023 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 19.597 | — | 0.029 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 43.619 | 1,120.606 | 40.405 | 2.519 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.655 | — | 18.138 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.034 | 1,131.740 | 13.976 | 2.411 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.795 | — | 7.258 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,894.766 | — | 57.469 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.5/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.531 | 0.513 |
| Parakeet TF32 PTX | 10.202 | 24.156 |
| Parakeet TF32 NVRTC | 8.160 | 22.622 |
| Parakeet TF32 nvcc | 8.312 | 22.760 |
| torch.compile FP32 | 8.235 | 11.804 |
| torch.compile TF32 | 3.772 | 7.515 |
| torch.compile SDPA TF32 | 3.911 | 6.892 |
| JAX jit FP32 | 8.809 | 48.818 |
| JAX jit TF32 | 4.659 | 15.858 |
| JAX tuned (QKV + SDPA) FP32 | 8.712 | 14.685 |
| JAX tuned (QKV + SDPA) TF32 | 3.812 | 6.393 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.617 | 1,320.558 | 0.601 | 2.935 |
| Parakeet (2D comprehension) | 24.929 | 1,069.664 | 0.467 | 1.279 |
| PyTorch (CUDA eager) | 301.981 | — | 0.432 | — |
| PyTorch (CUDA torch.compile) | 16.696 | — | 127.424 | — |
| JAX (CUDA jit) | 20.167 | — | 9.043 | — |
| Numba (parallel) | — | 1,048.284 | — | 1.964 |
| PyTorch (shifted stencil) | — | 16,666.699 | — | 16.814 |
| JAX (jit shifted stencil) | — | 2,277.596 | — | 3.290 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 73.150 | 758.582 | 2.717 | 1.275 |
| Parakeet (online parfor, O(N) mem) | 1,174.127 | 1,171.972 | 1.564 | 1.449 |
| PyTorch (CUDA eager) | 46.852 | — | 0.732 | — |
| PyTorch (CUDA torch.compile) | 16.645 | — | 33.710 | — |
| JAX (CUDA jit) | 13.299 | — | 5.254 | — |
| SciPy (cdist + logsumexp) | — | 22,782.751 | — | 22.677 |
| Numba (parallel online) | — | 1,233.011 | — | 3.216 |
| PyTorch (cdist + logsumexp) | — | 2,688.429 | — | 2.846 |
| JAX (jit + logsumexp) | — | 1,767.104 | — | 1.419 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.580 | 629.825 | 0.414 | 0.835 |
| Parakeet (NumPy vectorized) | 10.185 | 643.287 | 0.649 | 1.086 |
| PyTorch (CUDA eager) | 871.912 | — | 0.901 | — |
| JAX (CUDA jit) | 35.153 | — | 0.263 | — |
| NumPy (vectorized RK4) | — | 29,915.397 | — | 31.499 |
| Numba (parallel) | — | 609.837 | — | 1.191 |
| PyTorch (vectorized RK4) | — | 9,662.024 | — | 11.571 |
| JAX (jit + fori_loop) | — | 4,719.321 | — | 5.026 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,705.507 | 993.030 | 1.943 | 1.384 |
| Parakeet (par.value_and_grad) | 90.850 | 3,099.687 | 1.185 | 3.750 |
| Parakeet (closed-form grad) | 81.787 | 3,136.272 | 0.929 | 3.392 |
| PyTorch (CUDA autograd) | 41.663 | — | 0.396 | — |
| JAX (CUDA jit + value_and_grad) | 32.358 | — | 0.687 | — |
| NumPy (vectorized GD) | — | 3,146.630 | — | 2.736 |
| Numba (parallel) | — | 1,081.591 | — | 2.492 |
| PyTorch (autograd GD) | — | 6,106.084 | — | 6.286 |
| JAX (jit + value_and_grad) | — | 3,474.938 | — | 3.287 |
| scikit-learn (L-BFGS solver) | — | 683.516 | — | 0.717 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

The CPU suite measures sparse PageRank and independent dynamic-programming problems for DTW and Viterbi decoding.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/diverse_suite.py#L138)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)

![Sparse Graph PageRank (100k nodes, 2M edges, 25 iters)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 20.207 | 0.605 |
| Parakeet (comprehension) | 19.218 | 0.313 |
| Parakeet (loop, 1T) | 22.127 | 0.319 |
| SciPy (scipy.sparse CSR) | 56.187 | 0.058 |
| Numba (parallel) | 37.034 | 1.175 |
| PyTorch (sparse CSR mm) | 26.045 | 0.064 |
| JAX (jit segment_sum) | 155.479 | 0.401 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 1.928 | 0.257 |
| Parakeet (loop, 1T) | 29.552 | 0.263 |
| Numba (parallel) | 2.455 | 1.184 |
| NumPy (anti-diagonal batched) | 1,067.992 | 1.063 |
| PyTorch (anti-diagonal batched) | 187.161 | 0.181 |
| JAX (vmap + lax.scan) | 55.542 | 0.386 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor) | 3.167 | 0.291 |
| NumPy (batched vectorized) | 368.976 | 0.382 |
| Numba (parallel) | 3.403 | 1.763 |
| PyTorch (batched vectorized) | 62.367 | 0.088 |
| JAX (jit + lax.scan) | 31.760 | 0.235 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.481 | 16.697 | 0.683 | 2.220 |
| Parakeet (par.map) | 0.519 | — | 0.411 | — |
| Parakeet (comprehension) | 0.526 | 17.081 | 0.447 | 0.217 |
| PyTorch (torch.compile) | 0.156 | — | 5.192 | — |
| PyTorch (eager) | 0.669 | — | 0.182 | — |
| JAX (jit) | 0.421 | — | 0.295 | — |
| Parakeet (par operators) | — | 17.274 | — | 0.230 |
| Parakeet (loop, 1T) | — | 16.658 | — | 0.237 |
| NumPy (broadcast) | — | 159.980 | — | 0.171 |
| Numba (parallel) | — | 4.430 | — | 1.057 |
| Numba (1T) | — | 88.350 | — | 0.360 |
| PyTorch (CPU) | — | 23.690 | — | 0.082 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.261 | — | 0.413 | — |
| Parakeet (comprehension) | 0.242 | 3.700 | 0.343 | 0.212 |
| JAX (jit) | 5.047 | — | 0.212 | — |
| Parakeet (par operators) | — | 3.818 | — | 0.267 |
| Parakeet (loop, 1T) | — | 90.110 | — | 0.281 |
| NumPy (vectorized) | — | 1,274.157 | — | 1.166 |
| Numba (parallel) | — | 6.961 | — | 0.708 |
| Numba (1T) | — | 84.340 | — | 0.288 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.161 | — | 0.361 | — |
| Parakeet (NumPy) | 2.419 | 21.948 | 2.264 | 0.564 |
| Parakeet (comprehension) | 9.524 | 3.622 | 2.316 | 0.280 |
| PyTorch (torch.compile) | 0.420 | — | 1.816 | — |
| JAX (jit) | 0.729 | — | 2.575 | — |
| Parakeet (par operators) | — | 2.863 | — | 0.225 |
| Parakeet (loop, 1T) | — | 60.542 | — | 0.312 |
| NumPy (broadcast) | — | 1,025.283 | — | 1.034 |
| Numba (parallel) | — | 3.342 | — | 0.572 |
| PyTorch (broadcast) | — | 108.754 | — | 0.102 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.978 | 16.029 | 0.604 | 0.412 |
| Parakeet (par.parfor) | 27.009 | — | 0.450 | — |
| Parakeet (comprehension) | 0.808 | 19.394 | 0.468 | 0.358 |
| PyTorch (torch.compile) | 0.329 | — | 6.232 | — |
| JAX (jit) | 2.293 | — | 0.115 | — |
| Parakeet (par operators) | — | 8.403 | — | 0.299 |
| Parakeet (loop, 1T) | — | 60.739 | — | 0.336 |
| NumPy (slicing) | — | 25.877 | — | 0.030 |
| Numba (parallel) | — | 9.327 | — | 0.534 |
| PyTorch (conv2d) | — | 57.633 | — | 0.090 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.911 | — | 0.340 | — |
| JAX (associative_scan) | 1.109 | — | 2.210 | — |
| Parakeet (parallel scan) | — | 16.830 | — | 0.242 |
| Parakeet (SciPy lfilter) | — | 2.485 | — | 0.248 |
| Parakeet (1T) | — | 36.036 | — | 0.208 |
| SciPy (lfilter) | — | 59.795 | — | 0.065 |
| Numba (1T) | — | 20.086 | — | 0.168 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.409 | 13.530 | 1.005 | 0.517 |
| Parakeet (comprehension) | 4.278 | 13.160 | 0.824 | 0.526 |
| PyTorch (torch.compile) | 0.479 | — | 3.834 | — |
| JAX (jit) | 2.251 | — | 1.336 | — |
| Parakeet (loop, 1T) | — | 305.735 | — | 0.555 |
| NumPy (matmul + add.at) | — | 129.398 | — | 0.130 |
| Numba (parallel) | — | 13.124 | — | 3.393 |
| PyTorch (cdist + scatter) | — | 20.173 | — | 0.049 |
| scikit-learn (KMeans, 1 iter) | — | 55.089 | — | 0.104 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.5/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.809 | — | 0.590 |
| Parakeet (Myers, 1T) | — | 4.465 | — | 0.236 |
| Parakeet (naive DP, multicore) | — | 4.003 | — | 0.254 |
| edlib (C++ Myers) | — | 7.329 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.963 | — | 0.005 |
| Numba (parallel) | — | 1.114 | — | 2.428 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.758 | — | 1.641 | — |
| PyTorch (torch.compile float32) | 0.781 | — | 5.082 | — |
| Parakeet (tiled, multicore) | — | 31.173 | — | 1.799 |
| Parakeet (tiled, 1T) | — | 55.876 | — | 0.451 |
| Parakeet (naive loop, 1T) | — | 70.072 | — | 0.315 |
| RDKit (C++ BulkTanimoto) | — | 318.284 | — | 0.313 |
| Numba (parallel) | — | 3.579 | — | 0.868 |
| SciPy (cdist jaccard) | — | 7,697.907 | — | 7.833 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.113 | 7.496 | 1.198 | 0.051 |
| Parakeet (par.map, multicore) | — | 1.412 | — | 4.545 |
| Parakeet (comprehension, multicore) | — | 1.429 | — | 3.794 |
| Parakeet (naive loop, 1T) | — | 15.642 | — | 2.413 |
| NumPy (batched SVD) | — | 26.451 | — | 0.031 |
| Biotite (batched f32) | — | 25.853 | — | 0.026 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 32.187 | — | 0.685 | — |
| PyTorch (scatter_add) | 0.967 | — | 0.061 | — |
| Parakeet (scatter, multicore) | — | 22.580 | — | 0.337 |
| Parakeet (scatter, 1T) | — | 23.625 | — | 0.238 |
| Parakeet (naive loop, 1T) | — | 19.652 | — | 0.244 |
| NumPy (6× bincount) | — | 33.212 | — | 0.038 |
| Numba (1T) | — | 7.495 | — | 0.270 |
| Numba (parallel) | — | 77.502 | — | 3.545 |
| PyTorch (scatter) | — | 29.971 | — | 0.028 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.285 | 1.280 | 0.766 | 0.370 |
| Parakeet (par.parfor) | 0.307 | 1.237 | 0.572 | 0.300 |
| Parakeet (NumPy) | 0.560 | 6.630 | 6.107 | 2.323 |
| PyTorch (torch.compile) | 0.109 | — | 4.261 | — |
| JAX (jit) | 0.681 | — | 0.620 | — |
| Parakeet (loop, 1T) | — | 10.404 | — | 0.292 |
| NumPy (broadcast) | — | 32.229 | — | 0.038 |
| Biotite (dihedral) | — | 42.394 | — | 0.043 |
| Numba (parallel) | — | 1.497 | — | 0.985 |
| PyTorch (vectorized) | — | 10.824 | — | 0.034 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.792 | — | 0.606 | — |
| Parakeet (filter_pairs) | 2.104 | — | 0.536 | — |
| PyTorch (cdist + nonzero) | 1.153 | — | 0.082 | — |
| Parakeet (cell list, multicore) | — | 1.588 | — | 0.800 |
| Parakeet (filtered comprehension) | — | 1.987 | — | 0.300 |
| Parakeet (par.filter_pairs) | — | 2.870 | — | 0.285 |
| Parakeet (loop, 1T) | — | 15.185 | — | 0.274 |
| SciPy (cKDTree.query_pairs) | — | 5.606 | — | 0.006 |
| Biotite (CellList) | — | 7.712 | — | 0.015 |
| Numba (parallel O(N^2)) | — | 5.001 | — | 1.406 |
| SciPy (cdist full matrix) | — | 109.860 | — | 0.118 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.268 | 0.385 |
| Parakeet (traceback, multicore) | 1.308 | 0.631 |
| Parakeet (traceback, 1T) | 40.047 | 0.590 |
| Biopython (C PairwiseAligner) | 15.430 | 0.017 |
| Biotite (Cython align_optimal) | 23.746 | 0.026 |
| parasail (C SIMD) | 12.815 | 0.013 |
| Numba (parallel) | 1.587 | 1.439 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.514 | 0.573 |
| Parakeet (c, 1T) | 9.827 | 0.531 |
| minimap2 (mappy, multithreaded) | 93.493 | 0.096 |
| minimap2 (mappy, 1T) | 1,259.284 | 1.491 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 161.987 | 0.596 |
| Parakeet (read comprehension) | 169.766 | 0.685 |
| Parakeet (rolling loop, 1T) | 253.270 | 0.655 |
| Numba (parallel rolling) | 519.950 | 4.029 |
| Biotite (KmerAlphabet) | 5,410.710 | 10.560 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.161 | 0.771 |
| Parakeet (k-mer + EM, multicore) | 133.091 | 0.703 |
| Parakeet (rolling EC + EM, 1T) | 77.381 | 0.713 |
| salmon quant (C++ CLI, multithreaded) | 1,014.933 | 1.016 |
| minimap2 (mappy, multithreaded) + EM | 3,555.014 | 3.555 |
| Numba (parallel EC + EM) | 70.565 | 5.015 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.858 | 1.711 |
| Parakeet (1T) | 24.903 | 0.027 |
| Numba (parallel, 32T) | 10.941 | 13.025 |
| isovar (openvax Python) | 16,248.567 | 15.742 |
| Python (pure reference) | 2,468.678 | 2.450 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.5/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.821 | 0.570 |
| Parakeet (pandas, dense keys) | 3.248 | 0.960 |
| Parakeet (SeriesGroupBy .agg) | 3.159 | 0.668 |
| Parakeet (pandas, dynamic keys) | 52.035 | 0.897 |
| Parakeet (direct pd.DataFrame) | 58.711 | 0.059 |
| pandas (eager) | 18.956 | 0.031 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 51.712 | 0.753 |
| Parakeet (direct pd.DataFrame) | 56.400 | 0.062 |
| pandas (eager) | 15.849 | 0.025 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 14.043 | 0.969 |
| Parakeet (direct pd.DataFrame) | 17.805 | 0.031 |
| pandas (eager) | 8.061 | 0.019 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.290 | 0.360 |
| Parakeet (direct pd.DataFrame) | 6.026 | 0.006 |
| pandas (eager) | 4.856 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.246 | 0.562 |
| Parakeet (direct pd.Series) | 4.470 | 0.005 |
| pandas (eager) | 21.114 | 0.035 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 22.380 | 0.534 |
| Parakeet (direct pd.Series) | 8.761 | 0.022 |
| pandas (eager) | 25.993 | 0.031 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.607 | 0.459 |
| pandas (eager, object str) | 17.798 | 0.025 |
| Parakeet (direct pd.Series Arrow) | 1.916 | 0.002 |
| pandas (eager, pyarrow str) | 18.053 | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.479 | 0.663 |
| Parakeet (direct pd.Series Float64) | 11.625 | 0.010 |
| pandas (eager) | 26.422 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.160 | 0.394 |
| Parakeet (direct pd.DataFrame) | 7.954 | 0.009 |
| pandas (eager) | 23.804 | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.485 | 0.221 |
| Python class + NumPy (eager) | 1.427 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.212 | 0.184 |
| Parakeet (Alphabet LUT) | 1.001 | 0.174 |
| Parakeet (loop, 1T) | 2.707 | 0.147 |
| NumPy (broadcast) | 16.478 | 0.018 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.464 | 0.626 |
| Parakeet (comprehension) | 0.474 | 0.384 |
| Parakeet (par.* combinators) | 0.463 | 0.390 |
| Parakeet (par.map) | 0.549 | 0.381 |
| Parakeet (for loop) | 0.523 | 0.392 |
| Numba (parallel) | 0.315 | 1.101 |
| Faiss (IndexFlatL2) | 0.101 | 0.004 |
| SciPy (cKDTree) | 8.288 | 0.013 |
| scikit-learn (brute) | 1.406 | 0.027 |
| PyKeOps | 0.082 | 4.969 |
| PyTorch (cdist) | 0.367 | 0.014 |
| NumPy | 15.339 | 0.018 |
| JAX jit (blocked GEMM) | 0.608 | 0.217 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.242 | 0.454 |
| Parakeet (par.nn helpers) | 1.173 | 0.313 |
| Parakeet (comprehension) | 0.747 | 0.271 |
| Parakeet (par.* combinators) | 1.089 | 0.309 |
| Parakeet (for loop) | 3.098 | 0.349 |
| Numba (parallel) | 0.647 | 1.774 |
| PyKeOps | 0.193 | 4.700 |
| SciPy (cdist) | 1.316 | 0.008 |
| PyTorch (cdist) | 0.825 | 0.004 |
| NumPy | 15.499 | 0.016 |
| JAX jit (blocked GEMM) | 2.623 | 0.108 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.477 | 0.003 |
| Parakeet (comprehension) | 1.490 | 0.002 |
| Parakeet (par.* combinators) | 1.485 | 0.001 |
| Parakeet (par.map) | 1.472 | 0.002 |
| Parakeet (for loop) | 1.649 | 0.001 |
| Numba (parallel) | 4.118 | 0.005 |
| Faiss (IndexFlatL2) | 0.867 | 0.003 |
| SciPy (cKDTree) | 12.350 | 0.018 |
| scikit-learn (brute) | 18.251 | 0.019 |
| PyKeOps | 2.174 | 0.005 |
| PyTorch (cdist) | 1.359 | 0.018 |
| NumPy | 311.484 | 0.324 |
| JAX jit (blocked GEMM) | 5.073 | 0.184 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.542 | 0.007 |
| Parakeet (par.nn helpers) | 4.339 | 0.005 |
| Parakeet (comprehension) | 3.149 | 0.004 |
| Parakeet (par.* combinators) | 4.235 | 0.004 |
| Parakeet (for loop) | 20.697 | 0.017 |
| Numba (parallel) | 4.827 | 0.009 |
| PyKeOps | 4.231 | 0.016 |
| SciPy (cdist) | 80.721 | 0.081 |
| PyTorch (cdist) | 4.440 | 0.029 |
| NumPy | 348.601 | 0.373 |
| JAX jit (blocked GEMM) | 9.991 | 0.155 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.098 | 0.322 |
| Parakeet (par.nn helpers) | 2.210 | 0.306 |
| Parakeet (par.* combinators) | 10.698 | 0.970 |
| PyTorch SDPA | 0.380 | 0.005 |
| NumPy | 6.328 | 0.009 |
| JAX jit (causal SDPA) | 3.227 | 0.106 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.042 | 0.288 |
| Parakeet (par.nn helpers) | 2.023 | 0.291 |
| Parakeet (par.* combinators) | 35.825 | 0.281 |
| PyTorch (cross_entropy) | 0.442 | 0.004 |
| NumPy | 3.630 | 0.013 |
| JAX jit (blocked logsumexp) | 3.610 | 0.162 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.678 | 0.279 |
| Parakeet (comprehension) | 0.615 | 0.275 |
| Parakeet (NumPy broadcast) | 0.634 | 0.276 |
| Parakeet (for loop) | 0.664 | 0.266 |
| Numba (parallel) | 0.633 | 2.798 |
| Numba (serial) | 0.259 | 0.371 |
| PyTorch (scatter_add) | 0.455 | 0.002 |
| NumPy | 0.714 | 0.001 |
| JAX jit (segment sum) | 0.804 | 0.088 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.5 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`57d104fb00da`](https://github.com/iskandr/parakeet/commit/57d104fb00dac587f732e875495b4bc5fc30049e).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-pQLNb5Mq0GNS3TOJk5R4jQ) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-q6zK5QbGr19BeUn37STNnY) · [index_networks](https://modal.com/apps/iskandr/main/ap-XrUs4lCgLbowxkViFGQxXt) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-RHv9Bfk5JJMFm3RVmyJpFb) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-1U3K8rV4Av18jR15vTuKVc) · [nanogpt](https://modal.com/apps/iskandr/main/ap-V4YpgaAOAip82qm5NZggJo)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-D0aL9I0WK4wL5MOg51i894) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-B6fICRfvZsE1Nmp6Nk1gs0) · [index_networks](https://modal.com/apps/iskandr/main/ap-xGQwuYbBch13SLlzB79Sk9) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-t6h4ZcuYEfCRhG66qgeE0J) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-TE1icWCN6UZOi9zf8PApVr) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-3JaJvQ3NTNFcXATffR6HAJ) · [nanogpt](https://modal.com/apps/iskandr/main/ap-mUGeAvzDNhNcxpNPI292tU)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.5/benchmarks)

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
| Parakeet (planned) | 0.292 | 0.513 | 0.967 | 0.474 |
| Parakeet (source order) | 214.053 | 17.724 | 1.515 | 0.260 |
| JAX jit (factored) | 0.339 | 0.815 | 0.308 | 0.260 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.256 | 0.463 | 0.701 | 0.424 |
| Parakeet (source order) | 0.907 | 0.452 | 0.503 | 0.181 |
| JAX jit (factored) | 0.270 | 0.166 | 0.266 | 0.083 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.249 | 0.546 | 0.686 | 0.214 |
| Parakeet (source order) | 1.105 | 0.906 | 0.518 | 0.203 |
| JAX jit (factored) | 0.305 | 0.669 | 0.138 | 0.069 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.305 | 2.840 | 0.569 | 0.633 |
| JAX jit (sorted segment reductions) | 0.493 | 5.224 | 0.304 | 0.469 |

<!-- end measurements -->
