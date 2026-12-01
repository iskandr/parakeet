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
| Parakeet (NumPy broadcast) | 30.309 | 441.971 | 0.930 | 1.160 |
| Parakeet (comprehension) | 30.350 | 464.608 | 0.773 | 0.877 |
| Parakeet (par.* combinators) | 32.560 | 447.376 | 0.772 | 0.874 |
| Parakeet (par.map) | 30.260 | 464.536 | 0.318 | 0.853 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.559 | — | 0.310 | — |
| torch.compile | 18.177 | — | 8.060 | — |
| torch.compile (broadcast) | 76.565 | — | 7.084 | — |
| JAX jit | 130.391 | — | 0.412 | — |
| JAX jit (blocked GEMM) | 24.799 | 699.123 | 2.777 | 1.024 |
| Faiss (IndexFlatL2) | 16.571 | 1,321.012 | 0.116 | 1.524 |
| PyKeOps | 42.914 | 1,206.107 | 0.194 | 6.710 |
| Numba (parallel) | — | 1,598.357 | — | 2.870 |
| SciPy (cKDTree) | — | 3,276.737 | — | 3.360 |
| scikit-learn (brute) | — | 10,660.194 | — | 10.681 |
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
| Parakeet (NumPy style) · untiled | 6.513 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.201 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.537 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.241 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.313 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.290 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.296 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.297 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.356 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.590 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.388 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.493 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.172 | 2,654.885 | 2.551 | 3.064 |
| Parakeet (par.nn helpers) | 68.185 | 2,568.817 | 0.429 | 3.164 |
| Parakeet (comprehension) | 67.952 | 1,734.938 | 1.343 | 2.039 |
| Parakeet (par.* combinators) | 68.230 | 2,562.910 | 0.431 | 2.879 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.969 | — | 0.093 | — |
| torch.compile | 35.277 | — | 4.602 | — |
| torch.compile (broadcast) | 93.874 | — | 3.603 | — |
| JAX jit | 148.676 | — | 9.593 | — |
| JAX jit (blocked GEMM) | 49.314 | 6,131.634 | 2.266 | 6.532 |
| PyKeOps | 46.654 | 2,353.058 | 0.164 | 7.722 |
| Numba (parallel) | — | 2,440.492 | — | 4.235 |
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
| Parakeet (NumPy broadcast) | 28.518 | 3,540.293 | 2.995 | 3.840 |
| Parakeet (par.nn helpers) | 28.041 | 3,648.935 | 0.451 | 3.852 |
| Parakeet (par.* combinators) | 47.156 | 5,887.837 | 4.078 | 6.947 |
| CuPy | 122.977 | — | 6.735 | — |
| PyTorch SDPA | 13.293 | 242.123 | 0.119 | 0.251 |
| torch.compile | 13.462 | — | 0.142 | — |
| JAX jit | 23.047 | — | 4.240 | — |
| JAX jit (causal SDPA) | 22.988 | 2,323.230 | 0.729 | 2.248 |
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
| Parakeet (par.* combinators) | 16.608 | 15.175 | 0.528 | 0.419 |
| Parakeet (comprehension) | 13.557 | 19.332 | 0.481 | 0.304 |
| Parakeet (NumPy broadcast) | 13.524 | 19.915 | 0.354 | 0.312 |
| Parakeet (for loop) | 13.553 | 22.029 | 0.423 | 0.300 |
| CuPy | 26.387 | — | 1.181 | — |
| PyTorch (scatter_add) | 26.390 | 66.360 | 0.091 | 0.080 |
| torch.compile | 13.243 | — | 1.118 | — |
| JAX jit | 16.595 | — | 0.305 | — |
| JAX jit (segment sum) | 25.771 | 65.600 | 0.223 | 0.153 |
| Numba (parallel) | — | 19.590 | — | 2.503 |
| Numba (serial) | — | 42.465 | — | 0.409 |
| NumPy | — | 117.553 | — | 0.121 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 27.875 | 1.040 |
| Parakeet (pure BFS, multicore) | 14.401 | 1.167 |
| Parakeet (BFS->DFS, 1T) | 30.258 | 1.284 |
| Parakeet (BFS->DFS, multicore) | 16.032 | 1.303 |
| scikit-learn (HistGB) | 80.292 | 0.116 |
| LightGBM (1 tree) | 5.441 | 0.042 |
| XGBoost (hist, 1 tree) | 3.753 | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 11.655 | 0.013 |
| Parakeet (pure BFS, multicore) | 11.136 | 0.011 |
| Parakeet (BFS->DFS, 1T) | 11.248 | 0.012 |
| Parakeet (BFS->DFS, multicore) | 11.747 | 0.010 |
| scikit-learn (HistGB) | 63.970 | 0.078 |
| LightGBM (1 tree) | 8.690 | 0.034 |
| XGBoost (hist, 1 tree) | 4.332 | 0.012 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.702 | 9,531.436 | 2.254 | 11.449 |
| Parakeet (par.nn helpers) | 37.717 | 9,369.298 | 0.317 | 9.487 |
| Parakeet (par.* combinators) | 90.345 | 221,819.542 | 2.010 | 226.601 |
| CuPy | 74.971 | — | 0.808 | — |
| PyTorch (cross_entropy) | 19.999 | 871.191 | 0.022 | 1.019 |
| torch.compile | 12.857 | — | 2.160 | — |
| JAX jit | 15.544 | — | 5.509 | — |
| JAX jit (blocked logsumexp) | 22.697 | 1,862.895 | 1.774 | 2.663 |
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
| PyTorch eager FP32 | 6.649 | 29.521 | 0.530 | 0.129 | 0 | 0 | — |
| Parakeet functional FP32 | 4.532 | 42.756 | 11.443 | 8.740 | 6.5e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.515 | — | 8.353 | — | 7.8e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.272 | — | 10.852 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 2.360 | 16.001 | 12.376 | 21.550 | 3.8e-08 | 1e-07 | — |
| torch.compile TF32 | 2.418 | — | 4.307 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 2.510 | — | 7.778 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 1.875 | 24.222 | 35.500 | 1.447 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.493 | — | 12.008 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.446 | 23.990 | 8.624 | 0.649 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.120 | — | 4.940 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 59.578 | — | 9.331 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.553 | 166.898 | 0.026 | 0.474 | 0 | 0 | — |
| Parakeet functional FP32 | 24.714 | 304.561 | 19.639 | 22.296 | 2.4e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.469 | — | 15.782 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 9.910 | — | 21.362 | — | 7.9e-05 | — | 208 |
| torch.compile FP32 | 8.372 | 117.160 | 13.560 | 14.182 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.895 | — | 10.577 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.112 | — | 10.268 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.136 | 194.407 | 50.144 | 1.075 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.655 | — | 16.094 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.055 | 197.712 | 14.445 | 1.034 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.123 | — | 6.577 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 360.389 | — | 22.550 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.474 | 735.526 | 0.059 | 1.288 | 0 | 0 | — |
| Parakeet functional FP32 | 108.595 | 1,476.430 | 42.128 | 42.390 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 32.967 | — | 37.048 | — | 8.1e-05 (4 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 36.553 | — | 45.651 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.884 | 523.756 | 22.306 | 23.406 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.821 | — | 21.992 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.251 | — | 0.029 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 45.199 | 834.097 | 47.360 | 2.016 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.958 | — | 19.088 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.544 | 847.874 | 15.774 | 1.953 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.412 | — | 7.774 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,551.398 | — | 45.358 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.11/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 11.250 | 0.508 |
| Parakeet TF32 PTX | 10.342 | 24.208 |
| Parakeet TF32 NVRTC | 8.258 | 22.040 |
| Parakeet TF32 nvcc | 8.375 | 22.120 |
| torch.compile FP32 | 8.201 | 11.860 |
| torch.compile TF32 | 3.676 | 6.939 |
| torch.compile SDPA TF32 | 5.214 | 7.068 |
| JAX jit FP32 | 8.930 | 49.951 |
| JAX jit TF32 | 4.341 | 15.988 |
| JAX tuned (QKV + SDPA) FP32 | 8.079 | 14.182 |
| JAX tuned (QKV + SDPA) TF32 | 3.704 | 6.340 |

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
| Parakeet (par.parfor) | 36.067 | 1,371.870 | 0.572 | 3.299 |
| Parakeet (2D comprehension) | 25.338 | 1,103.188 | 0.358 | 1.407 |
| PyTorch (CUDA eager) | 301.606 | — | 0.421 | — |
| PyTorch (CUDA torch.compile) | 16.403 | — | 110.035 | — |
| JAX (CUDA jit) | 20.679 | — | 7.441 | — |
| Numba (parallel) | — | 1,088.493 | — | 2.097 |
| PyTorch (shifted stencil) | — | 17,697.794 | — | 16.679 |
| JAX (jit shifted stencil) | — | 2,434.055 | — | 3.653 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 61.891 | 799.886 | 2.495 | 1.406 |
| Parakeet (online parfor, O(N) mem) | 1,167.694 | 1,300.882 | 1.542 | 1.576 |
| PyTorch (CUDA eager) | 47.066 | — | 0.407 | — |
| PyTorch (CUDA torch.compile) | 16.327 | — | 26.998 | — |
| JAX (CUDA jit) | 12.674 | — | 3.663 | — |
| SciPy (cdist + logsumexp) | — | 24,050.497 | — | 25.488 |
| Numba (parallel online) | — | 1,247.216 | — | 3.401 |
| PyTorch (cdist + logsumexp) | — | 2,762.865 | — | 2.917 |
| JAX (jit + logsumexp) | — | 1,602.866 | — | 1.456 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.359 | 650.561 | 0.333 | 0.921 |
| Parakeet (NumPy vectorized) | 9.684 | 659.705 | 0.554 | 1.167 |
| PyTorch (CUDA eager) | 871.192 | — | 0.872 | — |
| JAX (CUDA jit) | 35.072 | — | 0.237 | — |
| NumPy (vectorized RK4) | — | 36,555.357 | — | 40.803 |
| Numba (parallel) | — | 626.349 | — | 1.369 |
| PyTorch (vectorized RK4) | — | 11,749.455 | — | 12.023 |
| JAX (jit + fori_loop) | — | 5,318.948 | — | 5.218 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,118.301 | 1,015.277 | 1.387 | 1.370 |
| Parakeet (par.value_and_grad) | 78.493 | 3,045.443 | 0.865 | 3.605 |
| Parakeet (closed-form grad) | 77.978 | 3,159.219 | 0.800 | 3.559 |
| PyTorch (CUDA autograd) | 35.109 | — | 0.190 | — |
| JAX (CUDA jit + value_and_grad) | 32.063 | — | 0.470 | — |
| NumPy (vectorized GD) | — | 2,748.052 | — | 2.634 |
| Numba (parallel) | — | 1,141.074 | — | 2.638 |
| PyTorch (autograd GD) | — | 7,584.256 | — | 7.883 |
| JAX (jit + value_and_grad) | — | 5,011.772 | — | 5.298 |
| scikit-learn (L-BFGS solver) | — | 547.750 | — | 0.596 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.11/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.578 | 21.862 | 0.382 | 0.706 |
| JAX (sorted segment sum) | 7.046 | — | 0.198 | — |
| Parakeet (comprehension) | — | 21.382 | — | 0.342 |
| Parakeet (loop, 1T) | — | 22.237 | — | 0.343 |
| SciPy (scipy.sparse CSR) | — | 61.040 | — | 0.075 |
| Numba (parallel) | — | 39.327 | — | 1.441 |
| PyTorch (sparse CSR mm) | — | 26.926 | — | 0.098 |
| JAX (jit segment_sum) | — | 186.243 | — | 0.509 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.496 | 1.683 | 0.376 | 0.310 |
| JAX (batched anti-diagonals) | 4.670 | — | 0.170 | — |
| Parakeet (loop, 1T) | — | 28.419 | — | 0.250 |
| Numba (parallel) | — | 2.673 | — | 1.115 |
| NumPy (anti-diagonal batched) | — | 1,075.610 | — | 1.078 |
| PyTorch (anti-diagonal batched) | — | 167.584 | — | 0.177 |
| JAX (vmap + lax.scan) | — | 53.487 | — | 0.411 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.606 | 2.907 | 0.462 | 0.310 |
| JAX (jit + lax.scan) | 3.796 | 37.374 | 0.186 | 0.251 |
| NumPy (batched vectorized) | — | 377.069 | — | 0.389 |
| Numba (parallel) | — | 4.139 | — | 1.766 |
| PyTorch (batched vectorized) | — | 101.080 | — | 0.101 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.509 | 19.182 | 0.413 | 2.903 |
| Parakeet (par.map) | 0.643 | — | 0.278 | — |
| Parakeet (comprehension) | 0.303 | 17.173 | 0.317 | 0.257 |
| PyTorch (torch.compile) | 0.141 | — | 3.445 | — |
| PyTorch (eager) | 0.661 | — | 0.116 | — |
| JAX (jit) | 0.409 | — | 0.194 | — |
| Parakeet (par operators) | — | 18.814 | — | 0.297 |
| Parakeet (loop, 1T) | — | 19.997 | — | 0.257 |
| NumPy (broadcast) | — | 190.457 | — | 0.241 |
| Numba (parallel) | — | 4.152 | — | 1.386 |
| Numba (1T) | — | 101.529 | — | 0.414 |
| PyTorch (CPU) | — | 18.218 | — | 0.105 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.222 | — | 0.292 | — |
| Parakeet (comprehension) | 0.225 | 4.346 | 0.330 | 0.254 |
| JAX (jit) | 4.597 | — | 0.162 | — |
| Parakeet (par operators) | — | 4.234 | — | 0.271 |
| Parakeet (loop, 1T) | — | 102.454 | — | 0.336 |
| NumPy (vectorized) | — | 603.459 | — | 0.644 |
| Numba (parallel) | — | 7.609 | — | 0.733 |
| Numba (1T) | — | 100.810 | — | 0.355 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.135 | — | 0.328 | — |
| Parakeet (NumPy) | 2.354 | 8.269 | 1.938 | 0.644 |
| Parakeet (comprehension) | 9.484 | 4.138 | 1.915 | 0.303 |
| PyTorch (torch.compile) | 0.420 | — | 1.348 | — |
| JAX (jit) | 0.665 | — | 1.541 | — |
| Parakeet (par operators) | — | 2.822 | — | 0.258 |
| Parakeet (loop, 1T) | — | 69.139 | — | 0.351 |
| NumPy (broadcast) | — | 1,151.435 | — | 1.201 |
| Numba (parallel) | — | 3.589 | — | 0.665 |
| PyTorch (broadcast) | — | 110.991 | — | 0.102 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.965 | 17.998 | 0.521 | 0.480 |
| Parakeet (par.parfor) | 26.819 | — | 0.361 | — |
| Parakeet (comprehension) | 0.762 | 20.374 | 0.351 | 0.399 |
| PyTorch (torch.compile) | 0.296 | — | 5.132 | — |
| JAX (jit) | 2.324 | — | 0.085 | — |
| Parakeet (par operators) | — | 9.943 | — | 0.384 |
| Parakeet (loop, 1T) | — | 67.048 | — | 0.410 |
| NumPy (slicing) | — | 43.495 | — | 0.041 |
| Numba (parallel) | — | 10.468 | — | 0.648 |
| PyTorch (conv2d) | — | 49.976 | — | 0.082 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.478 | — | 0.309 | — |
| JAX (associative_scan) | 1.031 | — | 1.800 | — |
| Parakeet (parallel scan) | — | 16.425 | — | 0.275 |
| Parakeet (SciPy lfilter) | — | 22.273 | — | 0.342 |
| Parakeet (1T) | — | 43.500 | — | 0.310 |
| SciPy (lfilter) | — | 80.822 | — | 0.081 |
| Numba (1T) | — | 30.259 | — | 0.182 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.183 | 15.076 | 0.873 | 0.613 |
| Parakeet (comprehension) | 4.167 | 14.861 | 0.775 | 0.612 |
| PyTorch (torch.compile) | 0.473 | — | 2.351 | — |
| JAX (jit) | 1.180 | — | 0.585 | — |
| Parakeet (loop, 1T) | — | 359.212 | — | 0.781 |
| NumPy (matmul + add.at) | — | 159.810 | — | 0.164 |
| Numba (parallel) | — | 15.175 | — | 3.744 |
| PyTorch (cdist + scatter) | — | 22.225 | — | 0.055 |
| scikit-learn (KMeans, 1 iter) | — | 68.029 | — | 0.120 |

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
| Parakeet (Myers, multicore) | — | 0.812 | — | 0.609 |
| Parakeet (Myers, 1T) | — | 4.522 | — | 0.232 |
| Parakeet (naive DP, multicore) | — | 3.823 | — | 0.262 |
| edlib (C++ Myers) | — | 7.353 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.105 | — | 0.005 |
| Numba (parallel) | — | 0.748 | — | 2.365 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.652 | — | 1.474 | — |
| PyTorch (torch.compile float32) | 0.765 | — | 3.482 | — |
| Parakeet (tiled, multicore) | — | 31.743 | — | 2.013 |
| Parakeet (tiled, 1T) | — | 56.683 | — | 0.611 |
| Parakeet (naive loop, 1T) | — | 71.493 | — | 0.262 |
| RDKit (C++ BulkTanimoto) | — | 310.066 | — | 0.309 |
| Numba (parallel) | — | 3.718 | — | 0.882 |
| SciPy (cdist jaccard) | — | 8,049.445 | — | 8.352 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 2.071 | 8.589 | 0.953 | 0.070 |
| Parakeet (par.map, multicore) | — | 1.576 | — | 5.296 |
| Parakeet (comprehension, multicore) | — | 1.427 | — | 4.421 |
| Parakeet (naive loop, 1T) | — | 15.905 | — | 2.551 |
| NumPy (batched SVD) | — | 26.943 | — | 0.032 |
| Biotite (batched f32) | — | 26.481 | — | 0.032 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 20.552 | — | 0.486 | — |
| PyTorch (scatter_add) | 0.922 | — | 0.077 | — |
| Parakeet (scatter, multicore) | — | 41.930 | — | 0.411 |
| Parakeet (scatter, 1T) | — | 29.167 | — | 0.266 |
| Parakeet (naive loop, 1T) | — | 27.331 | — | 0.285 |
| NumPy (6× bincount) | — | 78.705 | — | 0.149 |
| Numba (1T) | — | 7.581 | — | 0.300 |
| Numba (parallel) | — | 72.161 | — | 3.635 |
| PyTorch (scatter) | — | 16.203 | — | 0.030 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.287 | 1.285 | 0.683 | 0.371 |
| Parakeet (par.parfor) | 0.278 | 1.284 | 0.396 | 0.299 |
| Parakeet (NumPy) | 0.487 | 6.432 | 3.160 | 2.378 |
| PyTorch (torch.compile) | 0.099 | — | 2.996 | — |
| JAX (jit) | 0.319 | — | 0.504 | — |
| Parakeet (loop, 1T) | — | 10.442 | — | 0.296 |
| NumPy (broadcast) | — | 32.514 | — | 0.037 |
| Biotite (dihedral) | — | 42.583 | — | 0.044 |
| Numba (parallel) | — | 1.353 | — | 0.987 |
| PyTorch (vectorized) | — | 12.057 | — | 0.017 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.702 | — | 0.514 | — |
| Parakeet (filter_pairs) | 2.047 | — | 0.392 | — |
| PyTorch (cdist + nonzero) | 0.902 | — | 0.051 | — |
| Parakeet (cell list, multicore) | — | 1.720 | — | 0.822 |
| Parakeet (filtered comprehension) | — | 2.320 | — | 0.308 |
| Parakeet (par.filter_pairs) | — | 2.938 | — | 0.298 |
| Parakeet (loop, 1T) | — | 15.541 | — | 0.287 |
| SciPy (cKDTree.query_pairs) | — | 5.643 | — | 0.007 |
| Biotite (CellList) | — | 8.203 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 4.754 | — | 1.486 |
| SciPy (cdist full matrix) | — | 110.896 | — | 0.110 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.181 | 0.353 |
| Parakeet (traceback, multicore) | 1.348 | 0.618 |
| Parakeet (traceback, 1T) | 42.666 | 0.590 |
| Biopython (C PairwiseAligner) | 15.424 | 0.017 |
| Biotite (Cython align_optimal) | 24.729 | 0.026 |
| parasail (C SIMD) | 13.139 | 0.013 |
| Numba (parallel) | 1.366 | 1.483 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.584 | 0.606 |
| Parakeet (c, 1T) | 9.904 | 0.525 |
| minimap2 (mappy, multithreaded) | 94.972 | 0.097 |
| minimap2 (mappy, 1T) | 1,288.012 | 1.412 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 160.424 | 0.618 |
| Parakeet (read comprehension) | 161.639 | 0.725 |
| Parakeet (rolling loop, 1T) | 228.513 | 0.624 |
| Numba (parallel rolling) | 588.142 | 4.255 |
| Biotite (KmerAlphabet) | 6,147.404 | 11.156 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.107 | 0.810 |
| Parakeet (k-mer + EM, multicore) | 139.236 | 0.756 |
| Parakeet (rolling EC + EM, 1T) | 83.727 | 0.770 |
| salmon quant (C++ CLI, multithreaded) | 1,033.977 | 0.794 |
| minimap2 (mappy, multithreaded) + EM | 3,679.124 | 3.814 |
| Numba (parallel EC + EM) | 68.839 | 4.797 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.717 | 1.804 |
| Parakeet (1T) | 24.939 | 0.028 |
| Numba (parallel, 32T) | 11.599 | 14.772 |
| isovar (openvax Python) | 15,819.730 | 16.734 |
| Python (pure reference) | 2,442.513 | 2.543 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.11/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.920 | 0.676 |
| Parakeet (pandas, dense keys) | 4.078 | 1.085 |
| Parakeet (SeriesGroupBy .agg) | 4.200 | 0.763 |
| Parakeet (pandas, dynamic keys) | 61.906 | 0.947 |
| Parakeet (direct pd.DataFrame) | 71.265 | 0.066 |
| pandas (eager) | 22.843 | 0.030 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 52.599 | 0.771 |
| Parakeet (direct pd.DataFrame) | 52.710 | 0.050 |
| pandas (eager) | 15.045 | 0.030 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 15.029 | 0.960 |
| Parakeet (direct pd.DataFrame) | 19.600 | 0.023 |
| pandas (eager) | 8.710 | 0.022 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.807 | 0.394 |
| Parakeet (direct pd.DataFrame) | 9.069 | 0.009 |
| pandas (eager) | 5.556 | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.333 | 0.601 |
| Parakeet (direct pd.Series) | 4.792 | 0.004 |
| pandas (eager) | 22.104 | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 30.266 | 0.582 |
| Parakeet (direct pd.Series) | 9.635 | 0.028 |
| pandas (eager) | 28.817 | 0.034 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.716 | 0.465 |
| pandas (eager, object str) | 18.270 | 0.023 |
| Parakeet (direct pd.Series Arrow) | 2.122 | 0.003 |
| pandas (eager, pyarrow str) | 18.756 | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 11.410 | 0.728 |
| Parakeet (direct pd.Series Float64) | 11.462 | 0.010 |
| pandas (eager) | 27.001 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.339 | 0.413 |
| Parakeet (direct pd.DataFrame) | 8.460 | 0.009 |
| pandas (eager) | 24.163 | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.508 | 0.227 |
| Python class + NumPy (eager) | 1.445 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.281 | 0.183 |
| Parakeet (Alphabet LUT) | 0.990 | 0.183 |
| Parakeet (loop, 1T) | 2.776 | 0.156 |
| NumPy (broadcast) | 17.088 | 0.018 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.565 | 0.645 |
| Parakeet (comprehension) | 0.515 | 0.394 |
| Parakeet (par.* combinators) | 0.480 | 0.409 |
| Parakeet (par.map) | 0.572 | 0.411 |
| Parakeet (for loop) | 0.532 | 0.408 |
| Numba (parallel) | 0.387 | 1.189 |
| Faiss (IndexFlatL2) | 0.077 | 0.003 |
| SciPy (cKDTree) | 8.414 | 0.009 |
| scikit-learn (brute) | 1.217 | 0.023 |
| PyKeOps | 0.112 | 5.357 |
| PyTorch (cdist) | 0.468 | 0.022 |
| NumPy | 16.293 | 0.022 |
| JAX jit (blocked GEMM) | 0.565 | 0.229 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.139 | 0.483 |
| Parakeet (par.nn helpers) | 1.284 | 0.317 |
| Parakeet (comprehension) | 0.864 | 0.294 |
| Parakeet (par.* combinators) | 1.187 | 0.331 |
| Parakeet (for loop) | 3.521 | 0.321 |
| Numba (parallel) | 0.698 | 1.903 |
| PyKeOps | 0.193 | 5.107 |
| SciPy (cdist) | 1.451 | 0.007 |
| PyTorch (cdist) | 0.704 | 0.005 |
| NumPy | 16.663 | 0.017 |
| JAX jit (blocked GEMM) | 2.076 | 0.104 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.576 | 0.002 |
| Parakeet (comprehension) | 1.607 | 0.002 |
| Parakeet (par.* combinators) | 1.598 | 0.002 |
| Parakeet (par.map) | 1.515 | 0.002 |
| Parakeet (for loop) | 1.508 | 0.001 |
| Numba (parallel) | 4.179 | 0.004 |
| Faiss (IndexFlatL2) | 1.225 | 0.004 |
| SciPy (cKDTree) | 12.947 | 0.020 |
| scikit-learn (brute) | 18.174 | 0.019 |
| PyKeOps | 2.184 | 0.005 |
| PyTorch (cdist) | 1.452 | 0.016 |
| NumPy | 318.007 | 0.317 |
| JAX jit (blocked GEMM) | 4.587 | 0.089 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.643 | 0.005 |
| Parakeet (par.nn helpers) | 4.419 | 0.005 |
| Parakeet (comprehension) | 3.749 | 0.004 |
| Parakeet (par.* combinators) | 4.390 | 0.005 |
| Parakeet (for loop) | 24.909 | 0.021 |
| Numba (parallel) | 6.061 | 0.006 |
| PyKeOps | 4.354 | 0.012 |
| SciPy (cdist) | 86.569 | 0.085 |
| PyTorch (cdist) | 23.437 | 0.035 |
| NumPy | 358.718 | 0.350 |
| JAX jit (blocked GEMM) | 11.566 | 0.206 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.253 | 0.347 |
| Parakeet (par.nn helpers) | 2.384 | 0.306 |
| Parakeet (par.* combinators) | 10.132 | 0.987 |
| PyTorch SDPA | 0.396 | 0.004 |
| NumPy | 5.780 | 0.020 |
| JAX jit (causal SDPA) | 3.228 | 0.099 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.904 | 0.301 |
| Parakeet (par.nn helpers) | 2.055 | 0.296 |
| Parakeet (par.* combinators) | 29.406 | 0.273 |
| PyTorch (cross_entropy) | 0.401 | 0.004 |
| NumPy | 3.739 | 0.011 |
| JAX jit (blocked logsumexp) | 4.106 | 0.169 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.678 | 0.301 |
| Parakeet (comprehension) | 0.648 | 0.287 |
| Parakeet (NumPy broadcast) | 0.659 | 0.293 |
| Parakeet (for loop) | 0.591 | 0.271 |
| Numba (parallel) | 0.694 | 2.778 |
| Numba (serial) | 0.266 | 0.360 |
| PyTorch (scatter_add) | 0.460 | 0.001 |
| NumPy | 0.705 | 0.001 |
| JAX jit (segment sum) | 0.862 | 0.088 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.11 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`2b1026db3d70`](https://github.com/iskandr/parakeet/commit/2b1026db3d7002aa86b674a026101eb5fa0ca845).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-uLGPTuFk7TKnBksfp3MAWn) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-VWD7X5R6t2aFWYRhjWOiux) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-fNSlzh1jI0jEON9ey6mHt0) · [index_networks](https://modal.com/apps/iskandr/main/ap-tjtADXDEEj0edjBbk0xKUz) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-EvIq3dp44HUhxawgioJkCf) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-pcAHCf933YQe0dAkKeyEHI) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-nTuDwfoOnYwBE469pCa3QT) · [torch_interop](https://modal.com/apps/iskandr/main/ap-jUYJtyj3KKVMH1vtXrLmwG) · [nanogpt](https://modal.com/apps/iskandr/main/ap-dKQirXS8vy0WZ3ea7xgz1P) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-iMFIY3T00NIPanzP6iUsP5)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-luaBpw8qVXVK1gzzLE0pUc) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-uMWYwkN1qjzBQ0ASSFhFon) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-pYsYMCVU1ayDgIJRFi1AqV) · [index_networks](https://modal.com/apps/iskandr/main/ap-tVHiRIGzr1xKA6ZEjoXwpw) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-XDwLJzTEfTW0WRZuOm4gWp) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-E48o1EcdywEvqRqVq1imFA) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-j5FcSomSXHt3r4Uz2K4rYZ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-xhDox59vsvsmkf07F3FGXL) · [torch_interop](https://modal.com/apps/iskandr/main/ap-nvh28QT6ikhbEu8ISadnXP) · [nanogpt](https://modal.com/apps/iskandr/main/ap-4hFKx4Sv4lb4sXMtq7Wh3a) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-8M5MKstZLdMZFxwDradM64)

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
| Parakeet (planned) | 0.196 | 0.577 | 0.640 | 0.416 |
| Parakeet (source order) | 213.693 | 6.439 | 1.070 | 0.175 |
| JAX jit (factored) | 0.174 | 0.823 | 0.179 | 0.121 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.199 | 0.483 | 0.452 | 0.179 |
| Parakeet (source order) | 0.814 | 0.348 | 0.314 | 0.162 |
| JAX jit (factored) | 0.179 | 0.213 | 0.133 | 0.049 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.157 | 0.464 | 0.458 | 0.199 |
| Parakeet (source order) | 0.863 | 0.541 | 0.354 | 0.180 |
| JAX jit (factored) | 0.162 | 0.503 | 0.115 | 0.060 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.381 | 3.733 | 0.728 | 0.684 |
| JAX jit (sorted segment reductions) | 0.546 | 7.074 | 0.491 | 0.558 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.808 | 0.810 | 0.718 | 0.335 |
| JAX jit (rolling hyperplanes) | 4.982 | 1.483 | 0.386 | 0.217 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.807 | 1.409 | 0.336 | 0.544 |
| Parakeet (Arrow input) | 4.708 | 5.699 | 0.238 | 0.241 |
| pandas Categorical | — | 0.049 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.179 | 1.084 | 0.194 | 0.190 |
| JAX jit (static dictionary) | 0.164 | 0.355 | 0.075 | 0.104 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.259 | 1.486 | 0.283 | 0.514 |
| JAX jit (packed gather) | 0.160 | 0.835 | 0.099 | 0.382 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.557 | 14.179 | 0.003 | 0.567 |
| PyTorch eager | 0.338 | 2.197 | 0.001 | 0.003 |
| torch.compile | 0.349 | 0.474 | 1.085 | 2.229 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 7.277 | 1.557 | 1.433 | 0.554 |
| PyTorch eager | 0.049 | 0.291 | 0.130 | 0.037 |
| torch.compile | 0.086 | 0.298 | 3.917 | 17.814 |

<!-- end measurements -->
