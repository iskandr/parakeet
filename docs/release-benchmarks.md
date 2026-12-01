# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.14 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.14) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.361 | 418.142 | 0.640 | 1.093 |
| Parakeet (comprehension) | 30.333 | 427.802 | 0.549 | 0.833 |
| Parakeet (par.* combinators) | 32.554 | 416.622 | 0.557 | 0.832 |
| Parakeet (par.map) | 30.353 | 434.826 | 0.228 | 0.820 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.348 | — | 0.213 | — |
| torch.compile | 17.403 | — | 5.075 | — |
| torch.compile (broadcast) | 73.770 | — | 6.693 | — |
| JAX jit | 130.651 | — | 0.329 | — |
| JAX jit (blocked GEMM) | 24.637 | 1,100.233 | 1.781 | 1.074 |
| Faiss (IndexFlatL2) | 18.423 | 1,216.622 | 0.092 | 1.208 |
| PyKeOps | 42.902 | 1,211.611 | 0.154 | 6.412 |
| Numba (parallel) | — | 1,613.305 | — | 2.889 |
| SciPy (cKDTree) | — | 2,972.680 | — | 3.146 |
| scikit-learn (brute) | — | 10,275.673 | — | 10.703 |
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
| Parakeet (NumPy style) · untiled | 7.943 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.139 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.959 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.150 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.408 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.196 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.423 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.207 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 101.227 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.426 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 101.250 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.438 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.470 | 2,075.885 | 1.806 | 2.828 |
| Parakeet (par.nn helpers) | 68.483 | 1,950.079 | 0.323 | 2.356 |
| Parakeet (comprehension) | 68.591 | 1,515.015 | 0.976 | 1.826 |
| Parakeet (par.* combinators) | 68.468 | 1,925.538 | 0.318 | 2.257 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.698 | — | 0.089 | — |
| torch.compile | 34.473 | — | 3.456 | — |
| torch.compile (broadcast) | 90.936 | — | 2.773 | — |
| JAX jit | 148.851 | — | 8.055 | — |
| JAX jit (blocked GEMM) | 49.145 | 4,984.958 | 1.486 | 6.245 |
| PyKeOps | 46.757 | 2,363.343 | 0.134 | 7.229 |
| Numba (parallel) | — | 2,385.477 | — | 4.219 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.735 | 3,282.661 | 2.172 | 3.345 |
| Parakeet (par.nn helpers) | 27.684 | 2,904.709 | 0.327 | 3.661 |
| Parakeet (par.* combinators) | 47.171 | 5,584.315 | 3.000 | 6.756 |
| CuPy | 123.513 | — | 4.412 | — |
| PyTorch SDPA | 12.592 | 198.885 | 0.058 | 0.228 |
| torch.compile | 12.648 | — | 0.100 | — |
| JAX jit | 22.289 | — | 3.358 | — |
| JAX jit (causal SDPA) | 22.435 | 2,032.932 | 0.481 | 2.110 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.738 | 15.471 | 0.404 | 0.468 |
| Parakeet (comprehension) | 13.431 | 20.875 | 0.353 | 0.297 |
| Parakeet (NumPy broadcast) | 13.439 | 20.691 | 0.262 | 0.295 |
| Parakeet (for loop) | 13.438 | 23.745 | 0.297 | 0.292 |
| CuPy | 26.359 | — | 0.802 | — |
| PyTorch (scatter_add) | 26.325 | 64.734 | 0.062 | 0.073 |
| torch.compile | 13.199 | — | 0.756 | — |
| JAX jit | 16.205 | — | 0.144 | — |
| JAX jit (segment sum) | 25.173 | 58.163 | 0.132 | 0.152 |
| Numba (parallel) | — | 13.002 | — | 2.393 |
| Numba (serial) | — | 41.395 | — | 0.407 |
| NumPy | — | 111.086 | — | 0.111 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 29.745 | 1.008 |
| Parakeet (pure BFS, multicore) | 16.134 | 1.023 |
| Parakeet (BFS->DFS, 1T) | 29.032 | 1.185 |
| Parakeet (BFS->DFS, multicore) | 18.351 | 1.282 |
| scikit-learn (HistGB) | 110.591 | 0.170 |
| LightGBM (1 tree) | 5.789 | 0.106 |
| XGBoost (hist, 1 tree) | 3.750 | 0.020 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 10.719 | 0.012 |
| Parakeet (pure BFS, multicore) | 8.615 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 11.716 | 0.013 |
| Parakeet (BFS->DFS, multicore) | 8.822 | 0.010 |
| scikit-learn (HistGB) | 71.645 | 0.100 |
| LightGBM (1 tree) | 7.296 | 0.057 |
| XGBoost (hist, 1 tree) | 3.979 | 0.041 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.663 | 7,687.917 | 1.408 | 9.920 |
| Parakeet (par.nn helpers) | 37.665 | 9,467.879 | 0.237 | 8.358 |
| Parakeet (par.* combinators) | 86.976 | 162,069.152 | 1.449 | 161.019 |
| CuPy | 75.027 | — | 0.586 | — |
| PyTorch (cross_entropy) | 21.559 | 807.201 | 0.022 | 0.907 |
| torch.compile | 11.692 | — | 1.470 | — |
| JAX jit | 15.587 | — | 4.865 | — |
| JAX jit (blocked logsumexp) | 21.257 | 1,847.186 | 1.134 | 1.942 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 5.723 | 21.574 | 0.495 | 0.183 | 0 | 0 | — |
| Parakeet functional FP32 | 4.589 | 37.961 | 11.104 | 10.099 | 6.5e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.536 | — | 7.975 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.647 | — | 10.486 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 2.242 | 16.554 | 11.917 | 24.510 | 3.4e-08 | 1e-07 | — |
| torch.compile TF32 | 2.362 | — | 4.241 | — | 7.4e-05 | — | — |
| torch.compile SDPA TF32 | 2.429 | — | 7.699 | — | 7.2e-05 | — | — |
| JAX jit FP32 | 1.813 | 30.305 | 35.916 | 1.512 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.425 | — | 12.088 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.482 | 29.563 | 8.745 | 0.750 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.157 | — | 4.593 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 45.207 | — | 10.482 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.430 | 167.908 | 0.023 | 0.510 | 0 | 0 | — |
| Parakeet functional FP32 | 24.928 | 304.544 | 19.018 | 24.064 | 2.2e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.426 | — | 14.938 | — | 7.8e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.302 | — | 21.359 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.363 | 142.092 | 13.481 | 19.565 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.737 | — | 10.468 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.860 | — | 10.212 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.349 | 259.088 | 49.975 | 1.474 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.816 | — | 16.292 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.236 | 264.194 | 14.413 | 1.272 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 3.746 | — | 6.521 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 336.114 | — | 26.743 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.152 | 1,080.014 | 0.079 | 1.810 | 0 | 0 | — |
| Parakeet functional FP32 | 107.371 | 1,545.168 | 39.663 | 49.717 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.193 | — | 32.670 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.454 | — | 44.965 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.320 | 838.447 | 20.068 | 30.720 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.457 | — | 20.264 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.018 | — | 0.028 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.865 | 1,489.936 | 45.145 | 3.121 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.291 | — | 17.487 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.202 | 1,414.686 | 16.145 | 2.772 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.614 | — | 7.681 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,730.173 | — | 49.560 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.14/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.622 | 0.512 |
| Parakeet TF32 PTX | 10.505 | 23.681 |
| Parakeet TF32 NVRTC | 8.370 | 21.746 |
| Parakeet TF32 nvcc | 8.493 | 22.091 |
| torch.compile FP32 | 8.309 | 12.029 |
| torch.compile TF32 | 3.761 | 7.049 |
| torch.compile SDPA TF32 | 3.988 | 6.923 |
| JAX jit FP32 | 9.189 | 47.881 |
| JAX jit TF32 | 4.962 | 16.056 |
| JAX tuned (QKV + SDPA) FP32 | 8.361 | 14.533 |
| JAX tuned (QKV + SDPA) TF32 | 4.041 | 6.312 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.660 | 1,433.625 | 0.478 | 3.205 |
| Parakeet (2D comprehension) | 24.594 | 1,091.528 | 0.343 | 1.403 |
| PyTorch (CUDA eager) | 302.433 | — | 0.414 | — |
| PyTorch (CUDA torch.compile) | 17.270 | — | 103.092 | — |
| JAX (CUDA jit) | 27.137 | — | 6.167 | — |
| Numba (parallel) | — | 1,097.764 | — | 1.953 |
| PyTorch (shifted stencil) | — | 16,951.582 | — | 15.116 |
| JAX (jit shifted stencil) | — | 2,402.737 | — | 3.308 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 54.446 | 785.371 | 2.039 | 1.335 |
| Parakeet (online parfor, O(N) mem) | 1,176.363 | 1,300.395 | 1.503 | 1.551 |
| PyTorch (CUDA eager) | 46.526 | — | 0.496 | — |
| PyTorch (CUDA torch.compile) | 16.155 | — | 25.727 | — |
| JAX (CUDA jit) | 12.310 | — | 3.254 | — |
| SciPy (cdist + logsumexp) | — | 24,397.148 | — | 24.833 |
| Numba (parallel online) | — | 1,274.487 | — | 3.272 |
| PyTorch (cdist + logsumexp) | — | 2,692.466 | — | 2.904 |
| JAX (jit + logsumexp) | — | 1,944.580 | — | 2.112 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.448 | 638.466 | 0.280 | 0.861 |
| Parakeet (NumPy vectorized) | 9.662 | 658.693 | 0.503 | 1.092 |
| PyTorch (CUDA eager) | 874.196 | — | 0.878 | — |
| JAX (CUDA jit) | 34.504 | — | 0.182 | — |
| NumPy (vectorized RK4) | — | 32,939.655 | — | 39.510 |
| Numba (parallel) | — | 626.635 | — | 1.210 |
| PyTorch (vectorized RK4) | — | 9,509.531 | — | 10.590 |
| JAX (jit + fori_loop) | — | 5,075.877 | — | 5.620 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,564.076 | 1,063.389 | 1.659 | 1.369 |
| Parakeet (par.value_and_grad) | 77.920 | 3,750.210 | 0.796 | 4.045 |
| Parakeet (closed-form grad) | 73.052 | 3,604.412 | 0.765 | 3.962 |
| PyTorch (CUDA autograd) | 35.262 | — | 0.113 | — |
| JAX (CUDA jit + value_and_grad) | 31.215 | — | 0.421 | — |
| NumPy (vectorized GD) | — | 2,857.010 | — | 3.026 |
| Numba (parallel) | — | 1,142.420 | — | 2.611 |
| PyTorch (autograd GD) | — | 6,147.777 | — | 4.883 |
| JAX (jit + value_and_grad) | — | 4,381.384 | — | 4.042 |
| scikit-learn (L-BFGS solver) | — | 696.020 | — | 0.702 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.354 | 25.017 | 0.332 | 0.674 |
| JAX (sorted segment sum) | 6.731 | — | 0.172 | — |
| Parakeet (comprehension) | — | 24.490 | — | 0.339 |
| Parakeet (loop, 1T) | — | 24.997 | — | 0.323 |
| SciPy (scipy.sparse CSR) | — | 57.145 | — | 0.070 |
| Numba (parallel) | — | 43.981 | — | 1.188 |
| PyTorch (sparse CSR mm) | — | 28.678 | — | 0.080 |
| JAX (jit segment_sum) | — | 171.975 | — | 0.444 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.658 | 1.975 | 0.362 | 0.511 |
| JAX (batched anti-diagonals) | 4.091 | — | 0.149 | — |
| Parakeet (loop, 1T) | — | 28.427 | — | 0.266 |
| Numba (parallel) | — | 2.199 | — | 1.147 |
| NumPy (anti-diagonal batched) | — | 1,069.060 | — | 1.099 |
| PyTorch (anti-diagonal batched) | — | 190.545 | — | 0.289 |
| JAX (vmap + lax.scan) | — | 58.707 | — | 0.441 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.119 | 3.779 | 0.393 | 0.300 |
| JAX (jit + lax.scan) | 3.188 | 38.384 | 0.157 | 0.274 |
| NumPy (batched vectorized) | — | 390.419 | — | 0.413 |
| Numba (parallel) | — | 4.738 | — | 1.816 |
| PyTorch (batched vectorized) | — | 67.464 | — | 0.096 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.311 | 18.562 | 0.653 | 3.182 |
| Parakeet (par.map) | 0.333 | — | 0.320 | — |
| Parakeet (comprehension) | 0.302 | 24.829 | 0.296 | 0.232 |
| PyTorch (torch.compile) | 0.141 | — | 2.957 | — |
| PyTorch (eager) | 0.663 | — | 0.099 | — |
| JAX (jit) | 0.339 | — | 0.194 | — |
| Parakeet (par operators) | — | 24.925 | — | 0.286 |
| Parakeet (loop, 1T) | — | 20.913 | — | 0.264 |
| NumPy (broadcast) | — | 174.563 | — | 0.225 |
| Numba (parallel) | — | 4.359 | — | 1.152 |
| Numba (1T) | — | 87.444 | — | 0.386 |
| PyTorch (CPU) | — | 26.313 | — | 0.115 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.236 | — | 0.304 | — |
| Parakeet (comprehension) | 0.229 | 4.177 | 0.275 | 0.237 |
| JAX (jit) | 4.351 | — | 0.133 | — |
| Parakeet (par operators) | — | 4.293 | — | 0.258 |
| Parakeet (loop, 1T) | — | 98.787 | — | 0.320 |
| NumPy (vectorized) | — | 1,654.962 | — | 1.591 |
| Numba (parallel) | — | 7.535 | — | 0.752 |
| Numba (1T) | — | 88.459 | — | 0.346 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.130 | — | 0.247 | — |
| Parakeet (NumPy) | 2.361 | 23.553 | 1.810 | 0.632 |
| Parakeet (comprehension) | 8.583 | 5.395 | 1.805 | 0.306 |
| PyTorch (torch.compile) | 0.416 | — | 1.255 | — |
| JAX (jit) | 0.480 | — | 1.480 | — |
| Parakeet (par operators) | — | 3.346 | — | 0.275 |
| Parakeet (loop, 1T) | — | 62.754 | — | 0.343 |
| NumPy (broadcast) | — | 1,091.890 | — | 1.062 |
| Numba (parallel) | — | 4.186 | — | 0.655 |
| PyTorch (broadcast) | — | 118.996 | — | 0.114 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.966 | 14.533 | 0.469 | 0.471 |
| Parakeet (par.parfor) | 24.550 | — | 0.316 | — |
| Parakeet (comprehension) | 0.785 | 16.329 | 0.334 | 0.382 |
| PyTorch (torch.compile) | 0.298 | — | 4.177 | — |
| JAX (jit) | 2.140 | — | 0.068 | — |
| Parakeet (par operators) | — | 8.573 | — | 0.332 |
| Parakeet (loop, 1T) | — | 62.198 | — | 0.378 |
| NumPy (slicing) | — | 25.855 | — | 0.028 |
| Numba (parallel) | — | 8.915 | — | 0.548 |
| PyTorch (conv2d) | — | 41.173 | — | 0.086 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.936 | — | 0.273 | — |
| JAX (associative_scan) | 0.891 | — | 1.609 | — |
| Parakeet (parallel scan) | — | 18.898 | — | 0.339 |
| Parakeet (SciPy lfilter) | — | 3.054 | — | 0.262 |
| Parakeet (1T) | — | 32.668 | — | 0.232 |
| SciPy (lfilter) | — | 60.590 | — | 0.060 |
| Numba (1T) | — | 21.956 | — | 0.183 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.162 | 13.655 | 0.789 | 0.586 |
| Parakeet (comprehension) | 4.172 | 15.629 | 0.686 | 0.567 |
| PyTorch (torch.compile) | 0.471 | — | 1.983 | — |
| JAX (jit) | 1.015 | — | 0.445 | — |
| Parakeet (loop, 1T) | — | 336.082 | — | 0.744 |
| NumPy (matmul + add.at) | — | 143.654 | — | 0.147 |
| Numba (parallel) | — | 18.595 | — | 3.665 |
| PyTorch (cdist + scatter) | — | 23.137 | — | 0.091 |
| scikit-learn (KMeans, 1 iter) | — | 61.181 | — | 0.132 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.14/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.791 | — | 0.485 |
| Parakeet (Myers, 1T) | — | 4.055 | — | 0.184 |
| Parakeet (naive DP, multicore) | — | 3.195 | — | 0.208 |
| edlib (C++ Myers) | — | 5.395 | — | 0.005 |
| rapidfuzz (C++ SIMD) | — | 4.022 | — | 0.004 |
| Numba (parallel) | — | 0.689 | — | 1.925 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.683 | — | 1.368 | — |
| PyTorch (torch.compile float32) | 0.771 | — | 2.886 | — |
| Parakeet (tiled, multicore) | — | 21.529 | — | 1.793 |
| Parakeet (tiled, 1T) | — | 20.559 | — | 0.431 |
| Parakeet (naive loop, 1T) | — | 63.621 | — | 0.205 |
| RDKit (C++ BulkTanimoto) | — | 239.937 | — | 0.239 |
| Numba (parallel) | — | 1.840 | — | 0.640 |
| SciPy (cdist jaccard) | — | 6,685.528 | — | 6.689 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.004 | 6.750 | 0.782 | 0.046 |
| Parakeet (par.map, multicore) | — | 1.133 | — | 2.975 |
| Parakeet (comprehension, multicore) | — | 1.117 | — | 2.475 |
| Parakeet (naive loop, 1T) | — | 9.984 | — | 1.667 |
| NumPy (batched SVD) | — | 20.651 | — | 0.022 |
| Biotite (batched f32) | — | 18.600 | — | 0.021 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 23.933 | — | 0.468 | — |
| PyTorch (scatter_add) | 0.911 | — | 0.033 | — |
| Parakeet (scatter, multicore) | — | 15.598 | — | 0.257 |
| Parakeet (scatter, 1T) | — | 15.032 | — | 0.178 |
| Parakeet (naive loop, 1T) | — | 16.881 | — | 0.183 |
| NumPy (6× bincount) | — | 23.236 | — | 0.024 |
| Numba (1T) | — | 6.181 | — | 0.199 |
| Numba (parallel) | — | 56.285 | — | 1.935 |
| PyTorch (scatter) | — | 12.104 | — | 0.018 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.281 | 1.074 | 0.623 | 0.340 |
| Parakeet (par.parfor) | 0.283 | 1.194 | 0.394 | 0.252 |
| Parakeet (NumPy) | 0.495 | 5.760 | 3.070 | 2.201 |
| PyTorch (torch.compile) | 0.097 | — | 2.563 | — |
| JAX (jit) | 0.291 | — | 0.409 | — |
| Parakeet (loop, 1T) | — | 9.488 | — | 0.314 |
| NumPy (broadcast) | — | 24.715 | — | 0.023 |
| Biotite (dihedral) | — | 28.188 | — | 0.027 |
| Numba (parallel) | — | 1.198 | — | 0.735 |
| PyTorch (vectorized) | — | 9.347 | — | 0.014 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.712 | — | 0.450 | — |
| Parakeet (filter_pairs) | 2.027 | — | 0.366 | — |
| PyTorch (cdist + nonzero) | 0.891 | — | 0.036 | — |
| Parakeet (cell list, multicore) | — | 1.562 | — | 0.638 |
| Parakeet (filtered comprehension) | — | 1.815 | — | 0.245 |
| Parakeet (par.filter_pairs) | — | 2.242 | — | 0.214 |
| Parakeet (loop, 1T) | — | 12.679 | — | 0.218 |
| SciPy (cKDTree.query_pairs) | — | 4.511 | — | 0.005 |
| Biotite (CellList) | — | 5.827 | — | 0.008 |
| Numba (parallel O(N^2)) | — | 4.654 | — | 1.010 |
| SciPy (cdist full matrix) | — | 83.264 | — | 0.083 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 0.877 | 0.258 |
| Parakeet (traceback, multicore) | 1.046 | 0.406 |
| Parakeet (traceback, 1T) | 10.635 | 0.388 |
| Biopython (C PairwiseAligner) | 13.401 | 0.015 |
| Biotite (Cython align_optimal) | 18.156 | 0.019 |
| parasail (C SIMD) | 8.365 | 0.009 |
| Numba (parallel) | 1.124 | 1.101 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.303 | 0.474 |
| Parakeet (c, 1T) | 8.513 | 0.413 |
| minimap2 (mappy, multithreaded) | 83.507 | 0.086 |
| minimap2 (mappy, 1T) | 1,021.423 | 1.130 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 133.300 | 0.471 |
| Parakeet (read comprehension) | 139.060 | 0.526 |
| Parakeet (rolling loop, 1T) | 501.100 | 0.766 |
| Numba (parallel rolling) | 442.760 | 3.557 |
| Biotite (KmerAlphabet) | 5,689.760 | 9.318 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.118 | 0.602 |
| Parakeet (k-mer + EM, multicore) | 128.466 | 0.564 |
| Parakeet (rolling EC + EM, 1T) | 71.371 | 0.541 |
| salmon quant (C++ CLI, multithreaded) | 985.723 | 1.001 |
| minimap2 (mappy, multithreaded) + EM | 2,750.469 | 2.826 |
| Numba (parallel EC + EM) | 67.608 | 3.975 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.342 | 1.312 |
| Parakeet (1T) | 22.742 | 0.026 |
| Numba (parallel, 32T) | 8.655 | 10.412 |
| isovar (openvax Python) | 10,871.317 | 10.899 |
| Python (pure reference) | 1,722.774 | 1.762 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.958 | 0.724 |
| Parakeet (pandas, dense keys) | 3.927 | 1.080 |
| Parakeet (SeriesGroupBy .agg) | 4.092 | 0.826 |
| Parakeet (pandas, dynamic keys) | 70.553 | 1.020 |
| Parakeet (direct pd.DataFrame) | 76.671 | 0.116 |
| pandas (eager) | 23.716 | 0.033 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 72.875 | 0.963 |
| Parakeet (direct pd.DataFrame) | 62.684 | 0.103 |
| pandas (eager) | 30.390 | 0.039 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 17.926 | 1.054 |
| Parakeet (direct pd.DataFrame) | 26.164 | 0.029 |
| pandas (eager) | 10.097 | 0.023 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.576 | 0.458 |
| Parakeet (direct pd.DataFrame) | 9.756 | 0.012 |
| pandas (eager) | 5.977 | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.108 | 0.676 |
| Parakeet (direct pd.Series) | 6.273 | 0.006 |
| pandas (eager) | 25.477 | 0.044 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 34.935 | 0.701 |
| Parakeet (direct pd.Series) | 10.999 | 0.034 |
| pandas (eager) | 29.713 | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.996 | 0.559 |
| pandas (eager, object str) | 19.566 | 0.029 |
| Parakeet (direct pd.Series Arrow) | 3.159 | 0.105 |
| pandas (eager, pyarrow str) | 20.627 | 0.028 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 12.992 | 0.694 |
| Parakeet (direct pd.Series Float64) | 13.922 | 0.014 |
| pandas (eager) | 27.594 | 0.035 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 7.018 | 0.483 |
| Parakeet (direct pd.DataFrame) | 11.258 | 0.015 |
| pandas (eager) | 31.366 | 0.045 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.647 | 0.266 |
| Python class + NumPy (eager) | 1.938 | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 3.643 | 0.213 |
| Parakeet (Alphabet LUT) | 2.698 | 0.285 |
| Parakeet (loop, 1T) | 2.892 | 0.176 |
| NumPy (broadcast) | 23.044 | 0.020 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.460 | 0.621 |
| Parakeet (comprehension) | 0.465 | 0.388 |
| Parakeet (par.* combinators) | 0.543 | 0.389 |
| Parakeet (par.map) | 0.492 | 0.381 |
| Parakeet (for loop) | 0.463 | 0.387 |
| Numba (parallel) | 0.315 | 1.090 |
| Faiss (IndexFlatL2) | 0.062 | 0.003 |
| SciPy (cKDTree) | 8.328 | 0.008 |
| scikit-learn (brute) | 1.126 | 0.022 |
| PyKeOps | 0.091 | 5.095 |
| PyTorch (cdist) | 0.370 | 0.014 |
| NumPy | 16.550 | 0.019 |
| JAX jit (blocked GEMM) | 0.532 | 0.223 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.175 | 0.470 |
| Parakeet (par.nn helpers) | 1.244 | 0.333 |
| Parakeet (comprehension) | 0.794 | 0.299 |
| Parakeet (par.* combinators) | 1.220 | 0.318 |
| Parakeet (for loop) | 3.307 | 0.322 |
| Numba (parallel) | 0.720 | 1.890 |
| PyKeOps | 0.197 | 4.803 |
| SciPy (cdist) | 1.507 | 0.007 |
| PyTorch (cdist) | 0.630 | 0.004 |
| NumPy | 16.112 | 0.013 |
| JAX jit (blocked GEMM) | 2.184 | 0.102 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.421 | 0.002 |
| Parakeet (comprehension) | 1.481 | 0.002 |
| Parakeet (par.* combinators) | 1.480 | 0.002 |
| Parakeet (par.map) | 1.477 | 0.001 |
| Parakeet (for loop) | 1.439 | 0.001 |
| Numba (parallel) | 4.578 | 0.004 |
| Faiss (IndexFlatL2) | 0.986 | 0.002 |
| SciPy (cKDTree) | 12.458 | 0.019 |
| scikit-learn (brute) | 18.274 | 0.018 |
| PyKeOps | 2.177 | 0.004 |
| PyTorch (cdist) | 1.455 | 0.016 |
| NumPy | 311.725 | 0.312 |
| JAX jit (blocked GEMM) | 4.430 | 0.089 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.285 | 0.005 |
| Parakeet (par.nn helpers) | 4.338 | 0.004 |
| Parakeet (comprehension) | 3.681 | 0.004 |
| Parakeet (par.* combinators) | 4.285 | 0.004 |
| Parakeet (for loop) | 20.354 | 0.019 |
| Numba (parallel) | 6.293 | 0.007 |
| PyKeOps | 4.261 | 0.007 |
| SciPy (cdist) | 88.459 | 0.084 |
| PyTorch (cdist) | 4.170 | 0.027 |
| NumPy | 356.651 | 0.377 |
| JAX jit (blocked GEMM) | 11.881 | 0.125 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.910 | 0.297 |
| Parakeet (par.nn helpers) | 1.879 | 0.311 |
| Parakeet (par.* combinators) | 11.040 | 1.031 |
| PyTorch SDPA | 0.431 | 0.006 |
| NumPy | 5.607 | 0.024 |
| JAX jit (causal SDPA) | 4.261 | 0.106 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.284 | 0.317 |
| Parakeet (par.nn helpers) | 2.276 | 0.314 |
| Parakeet (par.* combinators) | 15.382 | 0.269 |
| PyTorch (cross_entropy) | 0.382 | 0.014 |
| NumPy | 3.727 | 0.005 |
| JAX jit (blocked logsumexp) | 3.567 | 0.157 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.760 | 0.291 |
| Parakeet (comprehension) | 0.689 | 0.303 |
| Parakeet (NumPy broadcast) | 0.688 | 0.296 |
| Parakeet (for loop) | 0.649 | 0.281 |
| Numba (parallel) | 0.696 | 2.580 |
| Numba (serial) | 0.271 | 0.377 |
| PyTorch (scatter_add) | 0.464 | 0.006 |
| NumPy | 0.717 | 0.001 |
| JAX jit (segment sum) | 0.826 | 0.096 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.14 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`6ff30a08669f`](https://github.com/iskandr/parakeet/commit/6ff30a08669f4fe10b064a4429b01a861c0ee0c0).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-MPJftaXBlug0s1JF58kX0B) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-hfSbyYDOL9GI8aQIVDn57n) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-BPi8wwiLoy3ybfeAD8uOl1) · [local_containers](https://modal.com/apps/iskandr/main/ap-D7fbu5oIRMunDAGaXYhIkX) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-FrAUywZVQRXBJx6x4F5biw) · [index_networks](https://modal.com/apps/iskandr/main/ap-oeee1XqPui1iUaQ47OjFr1) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-WiV4448jZ1pqwI8vxDmQh6) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-xC9J8atEEnBsu5R2C4oJ6y) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-94uZjNML32yYYhYYznigy2) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-oNx75MuDkmLKvRSRndklHW) · [torch_interop](https://modal.com/apps/iskandr/main/ap-SgyBzQNaMXrZkkdLYsieDg) · [nanogpt](https://modal.com/apps/iskandr/main/ap-qLvQmg3xTkyHo8u6uib4KB) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-bkP4YDQJQ6gMnRX4M1TDH7)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-hrjYa1Hst4wVtsPcUKbLIv) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-ECeh3JaOVLJnzI07fvbpjO) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-f70iz5vHt9eqJip6X381Ee) · [local_containers](https://modal.com/apps/iskandr/main/ap-5tGVMDXKvJMO5w04S5iN0G) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-eaIbO7yo8lD8Gq8kbC5OPp) · [index_networks](https://modal.com/apps/iskandr/main/ap-3v4YcseBLPLiPpAgaolWvv) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-NzxJhzeFWY18zg2ugydLf5) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-H9GbIgcB0521ktHsJlHEoG) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-auczJgkCzjLVln8LmsAK2m) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-u7zcUOR4iEXYQdXeuH7iVE) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-wInAhQtEIg2lvMR3Hq6RnZ) · [torch_interop](https://modal.com/apps/iskandr/main/ap-C5NMAnDbsdAfpu1jYwcSsU) · [nanogpt](https://modal.com/apps/iskandr/main/ap-SnFlQVEn6czU3tGxf6Kp1O) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-9WdtWZhkoe8DpXLEOMLLSJ)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.14/benchmarks)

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
| Parakeet (planned) | 0.306 | 0.806 | 0.987 | 0.653 |
| Parakeet (source order) | 213.799 | 9.280 | 1.493 | 0.264 |
| JAX jit (factored) | 0.361 | 0.987 | 0.334 | 0.477 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.281 | 0.759 | 0.663 | 0.228 |
| Parakeet (source order) | 0.919 | 0.765 | 0.472 | 0.206 |
| JAX jit (factored) | 0.327 | 0.296 | 0.247 | 0.098 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.271 | 0.703 | 0.674 | 0.255 |
| Parakeet (source order) | 1.131 | 1.003 | 0.513 | 0.232 |
| JAX jit (factored) | 0.287 | 0.704 | 0.187 | 0.079 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.319 | 2.966 | 0.557 | 0.627 |
| JAX jit (sorted segment reductions) | 0.488 | 5.287 | 0.305 | 0.458 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.600 | 1.629 | 0.529 | 0.555 |
| JAX jit (rolling hyperplanes) | 3.216 | 4.366 | 0.271 | 0.401 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.863 | 1.465 | 0.335 | 0.417 |
| Parakeet (Arrow input) | 4.831 | 4.389 | 0.239 | 0.170 |
| pandas Categorical | — | 0.032 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.192 | 0.892 | 0.195 | 0.141 |
| JAX jit (static dictionary) | 0.174 | 0.379 | 0.079 | 0.078 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.237 | 1.219 | 0.292 | 0.474 |
| JAX jit (packed gather) | 0.166 | 0.957 | 0.101 | 0.150 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.380 | 13.940 | 0.005 | 0.576 |
| PyTorch eager | 0.223 | 3.224 | 0.001 | 0.004 |
| torch.compile | 0.229 | 0.482 | 1.009 | 2.362 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.644 | 1.392 | 1.352 | 0.529 |
| PyTorch eager | 0.042 | 0.333 | 0.111 | 0.033 |
| torch.compile | 0.060 | 0.249 | 3.598 | 16.963 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.510 | 2.341 | 1.587 | 0.778 |
| xarray with CuPy | 0.485 | — | 0.321 | — |
| xarray with NumPy | — | 3.490 | — | 0.006 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.322 | 2.216 | 0.410 | 0.265 |
| CuPy sparse | 0.488 | — | 8.345 | — |
| SciPy sparse | — | 5.252 | — | 0.008 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.593 | 1.805 | 0.489 | 0.291 |
| CuPy | 1.475 | — | 5.632 | — |
| Parakeet (Arrow batch to result) | 3.956 | 2.688 | 0.005 | 0.003 |
| NumPy | — | 0.372 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 7.124 | 18.473 | 2.345 | 0.880 |
| CuPy | 0.907 | — | 6.126 | — |
| NumPy | — | 3.674 | — | 0.006 |

<!-- end measurements -->
