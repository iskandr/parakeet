# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.13 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.13) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.379 | 555.572 | 0.773 | 1.493 |
| Parakeet (comprehension) | 30.396 | 576.216 | 0.666 | 1.151 |
| Parakeet (par.* combinators) | 32.625 | 546.515 | 0.661 | 1.023 |
| Parakeet (par.map) | 30.385 | 609.054 | 0.271 | 1.084 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.155 | — | 0.274 | — |
| torch.compile | 19.212 | — | 7.205 | — |
| torch.compile (broadcast) | 79.526 | — | 7.100 | — |
| JAX jit | 130.872 | — | 0.371 | — |
| JAX jit (blocked GEMM) | 25.102 | 969.233 | 2.268 | 1.504 |
| Faiss (IndexFlatL2) | 17.601 | 2,123.937 | 0.113 | 2.407 |
| PyKeOps | 43.052 | 1,444.897 | 0.174 | 7.944 |
| Numba (parallel) | — | 1,955.125 | — | 3.761 |
| SciPy (cKDTree) | — | 6,065.983 | — | 6.028 |
| scikit-learn (brute) | — | 11,978.663 | — | 12.712 |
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
| Parakeet (NumPy style) · untiled | 6.520 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.211 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.533 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.233 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.431 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.256 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.402 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.268 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.322 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.495 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.378 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.500 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.425 | 2,427.277 | 1.971 | 2.890 |
| Parakeet (par.nn helpers) | 68.482 | 2,314.163 | 0.372 | 2.906 |
| Parakeet (comprehension) | 68.316 | 1,882.925 | 1.043 | 2.185 |
| Parakeet (par.* combinators) | 68.447 | 2,309.084 | 0.372 | 2.676 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.694 | — | 0.108 | — |
| torch.compile | 37.309 | — | 4.437 | — |
| torch.compile (broadcast) | 97.566 | — | 3.399 | — |
| JAX jit | 150.275 | — | 6.466 | — |
| JAX jit (blocked GEMM) | 50.527 | 5,511.090 | 1.727 | 7.274 |
| PyKeOps | 46.963 | 2,814.374 | 0.158 | 8.289 |
| Numba (parallel) | — | 2,674.269 | — | 4.940 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.986 | 3,308.004 | 2.390 | 4.014 |
| Parakeet (par.nn helpers) | 28.023 | 3,417.320 | 0.391 | 3.710 |
| Parakeet (par.* combinators) | 46.619 | 6,925.147 | 2.972 | 8.647 |
| CuPy | 125.334 | — | 5.499 | — |
| PyTorch SDPA | 13.993 | 223.554 | 0.079 | 0.359 |
| torch.compile | 14.028 | — | 0.152 | — |
| JAX jit | 23.926 | — | 3.479 | — |
| JAX jit (causal SDPA) | 23.800 | 4,874.320 | 0.572 | 3.596 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.521 | 17.458 | 0.486 | 0.576 |
| Parakeet (comprehension) | 13.509 | 16.739 | 0.436 | 0.371 |
| Parakeet (NumPy broadcast) | 13.520 | 17.161 | 0.328 | 0.387 |
| Parakeet (for loop) | 13.505 | 16.101 | 0.362 | 0.395 |
| CuPy | 26.360 | — | 1.013 | — |
| PyTorch (scatter_add) | 26.364 | 83.212 | 0.073 | 0.084 |
| torch.compile | 13.252 | — | 1.097 | — |
| JAX jit | 13.360 | — | 0.190 | — |
| JAX jit (segment sum) | 25.564 | 192.130 | 0.174 | 0.209 |
| Numba (parallel) | — | 22.831 | — | 3.218 |
| Numba (serial) | — | 50.233 | — | 0.449 |
| NumPy | — | 160.144 | — | 0.146 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 25.206 | 0.997 |
| Parakeet (pure BFS, multicore) | 13.916 | 1.015 |
| Parakeet (BFS->DFS, 1T) | 28.452 | 1.194 |
| Parakeet (BFS->DFS, multicore) | 15.307 | 1.291 |
| scikit-learn (HistGB) | 75.078 | 0.129 |
| LightGBM (1 tree) | 5.034 | 0.039 |
| XGBoost (hist, 1 tree) | 4.195 | 0.020 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 11.072 | 0.015 |
| Parakeet (pure BFS, multicore) | 7.946 | 0.009 |
| Parakeet (BFS->DFS, 1T) | 12.597 | 0.013 |
| Parakeet (BFS->DFS, multicore) | 7.979 | 0.008 |
| scikit-learn (HistGB) | 61.151 | 0.078 |
| LightGBM (1 tree) | 6.942 | 0.031 |
| XGBoost (hist, 1 tree) | 3.921 | 0.013 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.014 | 11,930.547 | 1.848 | 11.186 |
| Parakeet (par.nn helpers) | 38.040 | 10,749.203 | 0.290 | 11.046 |
| Parakeet (par.* combinators) | 89.178 | 211,423.303 | 1.759 | 208.112 |
| CuPy | 76.680 | — | 0.693 | — |
| PyTorch (cross_entropy) | 21.113 | 2,692.004 | 0.033 | 2.438 |
| torch.compile | 13.755 | — | 2.111 | — |
| JAX jit | 16.360 | — | 4.829 | — |
| JAX jit (blocked logsumexp) | 23.197 | 2,380.886 | 1.314 | 2.982 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.184 | 54.395 | 0.511 | 0.195 | 0 | 0 | — |
| Parakeet functional FP32 | 4.638 | 49.213 | 11.480 | 11.997 | 9.7e-08 | 9.9e-08 | 82 |
| Parakeet functional TF32 | 3.647 | — | 8.353 | — | 7.5e-05 | — | 96 |
| Parakeet nn.Module TF32 | 4.902 | — | 11.400 | — | 7.5e-05 | — | 112 |
| torch.compile FP32 | 2.307 | 13.979 | 11.964 | 27.495 | 4.7e-08 | 1e-07 | — |
| torch.compile TF32 | 2.376 | — | 4.207 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 2.405 | — | 7.638 | — | 7e-05 | — | — |
| JAX jit FP32 | 1.928 | 30.788 | 35.739 | 1.507 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.478 | — | 11.929 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.456 | 31.399 | 8.416 | 0.762 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.140 | — | 4.701 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 46.551 | — | 10.752 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 11.445 | 197.783 | 0.024 | 0.383 | 0 | 0 | — |
| Parakeet functional FP32 | 24.790 | 323.553 | 19.594 | 28.666 | 2.3e-07 | 1.8e-07 | 149 |
| Parakeet functional TF32 | 8.411 | — | 15.586 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.274 | — | 21.142 | — | 7.9e-05 (1 outlier leaf) | — | 208 |
| torch.compile FP32 | 8.307 | 168.749 | 13.324 | 20.611 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.957 | — | 10.373 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 3.934 | — | 10.032 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.023 | 291.051 | 48.182 | 1.342 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 4.790 | — | 16.002 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.225 | 263.609 | 14.179 | 1.234 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 3.883 | — | 6.430 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 380.308 | — | 26.794 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.458 | 1,135.274 | 0.059 | 1.922 | 0 | 0 | — |
| Parakeet functional FP32 | 106.853 | 1,803.352 | 40.691 | 62.180 | 2.5e-07 | 1.2e-07 | 216 |
| Parakeet functional TF32 | 31.177 | — | 33.868 | — | 8.2e-05 (5 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.445 | — | 44.555 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.725 | 876.763 | 21.217 | 34.893 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.548 | — | 18.511 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 20.300 | — | 0.029 | — | 8e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 44.553 | 1,194.148 | 48.942 | 2.738 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.724 | — | 18.676 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.683 | 1,141.614 | 15.761 | 2.522 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.726 | — | 7.620 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,780.904 | — | 60.444 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.13/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.508 | 0.704 |
| Parakeet TF32 PTX | 11.035 | 33.866 |
| Parakeet TF32 NVRTC | 8.622 | 30.666 |
| Parakeet TF32 nvcc | 8.793 | 31.573 |
| torch.compile FP32 | 8.397 | 16.997 |
| torch.compile TF32 | 4.639 | 10.027 |
| torch.compile SDPA TF32 | 4.923 | 9.132 |
| JAX jit FP32 | 11.709 | 55.532 |
| JAX jit TF32 | 6.740 | 17.632 |
| JAX tuned (QKV + SDPA) FP32 | 9.466 | 16.470 |
| JAX tuned (QKV + SDPA) TF32 | 5.294 | 7.299 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.796 | 1,225.560 | 0.408 | 2.993 |
| Parakeet (2D comprehension) | 25.165 | 991.350 | 0.285 | 1.222 |
| PyTorch (CUDA eager) | 301.854 | — | 0.384 | — |
| PyTorch (CUDA torch.compile) | 16.326 | — | 81.887 | — |
| JAX (CUDA jit) | 24.086 | — | 4.372 | — |
| Numba (parallel) | — | 985.724 | — | 1.868 |
| PyTorch (shifted stencil) | — | 15,695.120 | — | 16.340 |
| JAX (jit shifted stencil) | — | 2,050.514 | — | 2.848 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 43.169 | 754.501 | 1.533 | 1.234 |
| Parakeet (online parfor, O(N) mem) | 1,178.462 | 1,184.712 | 1.453 | 1.407 |
| PyTorch (CUDA eager) | 46.509 | — | 0.251 | — |
| PyTorch (CUDA torch.compile) | 16.022 | — | 18.119 | — |
| JAX (CUDA jit) | 12.314 | — | 4.123 | — |
| SciPy (cdist + logsumexp) | — | 21,877.520 | — | 21.791 |
| Numba (parallel online) | — | 1,177.334 | — | 3.149 |
| PyTorch (cdist + logsumexp) | — | 2,942.480 | — | 2.930 |
| JAX (jit + logsumexp) | — | 1,092.026 | — | 1.303 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.829 | 611.908 | 0.237 | 0.810 |
| Parakeet (NumPy vectorized) | 9.709 | 604.495 | 0.423 | 1.021 |
| PyTorch (CUDA eager) | 870.786 | — | 0.871 | — |
| JAX (CUDA jit) | 34.489 | — | 0.154 | — |
| NumPy (vectorized RK4) | — | 46,727.361 | — | 44.490 |
| Numba (parallel) | — | 585.005 | — | 1.151 |
| PyTorch (vectorized RK4) | — | 5,156.626 | — | 6.063 |
| JAX (jit + fori_loop) | — | 5,474.619 | — | 5.370 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 964.403 | 668.855 | 1.215 | 0.940 |
| Parakeet (par.value_and_grad) | 73.663 | 2,123.481 | 0.696 | 2.653 |
| Parakeet (closed-form grad) | 71.093 | 2,355.118 | 0.669 | 2.684 |
| PyTorch (CUDA autograd) | 35.009 | — | 0.098 | — |
| JAX (CUDA jit + value_and_grad) | 31.109 | — | 0.340 | — |
| NumPy (vectorized GD) | — | 2,694.428 | — | 2.642 |
| Numba (parallel) | — | 678.133 | — | 1.985 |
| PyTorch (autograd GD) | — | 3,526.256 | — | 3.871 |
| JAX (jit + value_and_grad) | — | 2,973.200 | — | 3.350 |
| scikit-learn (L-BFGS solver) | — | 567.336 | — | 0.592 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.262 | 26.766 | 0.280 | 0.616 |
| JAX (sorted segment sum) | 6.547 | — | 0.141 | — |
| Parakeet (comprehension) | — | 24.271 | — | 0.307 |
| Parakeet (loop, 1T) | — | 25.715 | — | 0.305 |
| SciPy (scipy.sparse CSR) | — | 56.263 | — | 0.059 |
| Numba (parallel) | — | 41.812 | — | 1.171 |
| PyTorch (sparse CSR mm) | — | 20.742 | — | 0.060 |
| JAX (jit segment_sum) | — | 198.634 | — | 0.417 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.603 | 2.005 | 0.296 | 0.242 |
| JAX (batched anti-diagonals) | 3.676 | — | 0.118 | — |
| Parakeet (loop, 1T) | — | 27.071 | — | 0.505 |
| Numba (parallel) | — | 2.657 | — | 0.969 |
| NumPy (anti-diagonal batched) | — | 1,015.144 | — | 1.030 |
| PyTorch (anti-diagonal batched) | — | 173.408 | — | 0.172 |
| JAX (vmap + lax.scan) | — | 58.978 | — | 0.367 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.380 | 2.946 | 0.338 | 0.275 |
| JAX (jit + lax.scan) | 2.970 | 32.951 | 0.115 | 0.226 |
| NumPy (batched vectorized) | — | 357.794 | — | 0.373 |
| Numba (parallel) | — | 3.443 | — | 1.519 |
| PyTorch (batched vectorized) | — | 59.734 | — | 0.074 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.245 | 9.428 | 0.295 | 2.487 |
| Parakeet (par.map) | 0.267 | — | 0.233 | — |
| Parakeet (comprehension) | 0.255 | 8.040 | 0.226 | 0.242 |
| PyTorch (torch.compile) | 0.127 | — | 2.143 | — |
| PyTorch (eager) | 0.657 | — | 0.051 | — |
| JAX (jit) | 0.266 | — | 0.144 | — |
| Parakeet (par operators) | — | 10.798 | — | 0.260 |
| Parakeet (loop, 1T) | — | 10.909 | — | 0.264 |
| NumPy (broadcast) | — | 179.679 | — | 0.209 |
| Numba (parallel) | — | 4.064 | — | 1.192 |
| Numba (1T) | — | 101.727 | — | 0.408 |
| PyTorch (CPU) | — | 22.497 | — | 0.074 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.195 | — | 0.226 | — |
| Parakeet (comprehension) | 0.208 | 3.992 | 0.222 | 0.255 |
| JAX (jit) | 4.439 | — | 0.107 | — |
| Parakeet (par operators) | — | 4.162 | — | 0.258 |
| Parakeet (loop, 1T) | — | 98.617 | — | 0.334 |
| NumPy (vectorized) | — | 1,602.609 | — | 1.273 |
| Numba (parallel) | — | 7.700 | — | 0.788 |
| Numba (1T) | — | 94.428 | — | 0.369 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.138 | — | 0.238 | — |
| Parakeet (NumPy) | 2.354 | 22.188 | 1.606 | 0.677 |
| Parakeet (comprehension) | 9.441 | 4.000 | 1.614 | 0.275 |
| PyTorch (torch.compile) | 0.395 | — | 0.980 | — |
| JAX (jit) | 0.408 | — | 1.565 | — |
| Parakeet (par operators) | — | 2.915 | — | 0.235 |
| Parakeet (loop, 1T) | — | 68.165 | — | 0.336 |
| NumPy (broadcast) | — | 1,144.996 | — | 1.165 |
| Numba (parallel) | — | 3.856 | — | 0.663 |
| PyTorch (broadcast) | — | 111.611 | — | 0.101 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.941 | 18.286 | 0.412 | 0.506 |
| Parakeet (par.parfor) | 24.384 | — | 0.278 | — |
| Parakeet (comprehension) | 0.722 | 18.198 | 0.284 | 0.403 |
| PyTorch (torch.compile) | 0.278 | — | 2.720 | — |
| JAX (jit) | 2.092 | — | 0.062 | — |
| Parakeet (par operators) | — | 10.221 | — | 0.345 |
| Parakeet (loop, 1T) | — | 64.113 | — | 0.370 |
| NumPy (slicing) | — | 58.930 | — | 0.054 |
| Numba (parallel) | — | 10.552 | — | 0.637 |
| PyTorch (conv2d) | — | 52.059 | — | 0.096 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.558 | — | 0.233 | — |
| JAX (associative_scan) | 0.805 | — | 1.275 | — |
| Parakeet (parallel scan) | — | 18.458 | — | 0.286 |
| Parakeet (SciPy lfilter) | — | 2.714 | — | 0.296 |
| Parakeet (1T) | — | 36.450 | — | 0.225 |
| SciPy (lfilter) | — | 66.263 | — | 0.065 |
| Numba (1T) | — | 22.469 | — | 0.196 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.154 | 14.816 | 0.664 | 0.580 |
| Parakeet (comprehension) | 4.155 | 16.005 | 0.591 | 0.581 |
| PyTorch (torch.compile) | 0.382 | — | 1.522 | — |
| JAX (jit) | 0.813 | — | 0.403 | — |
| Parakeet (loop, 1T) | — | 348.189 | — | 0.773 |
| NumPy (matmul + add.at) | — | 143.841 | — | 0.145 |
| Numba (parallel) | — | 14.985 | — | 3.660 |
| PyTorch (cdist + scatter) | — | 20.612 | — | 0.049 |
| scikit-learn (KMeans, 1 iter) | — | 64.624 | — | 0.111 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.13/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.926 | — | 0.641 |
| Parakeet (Myers, 1T) | — | 4.893 | — | 0.234 |
| Parakeet (naive DP, multicore) | — | 4.606 | — | 0.278 |
| edlib (C++ Myers) | — | 7.443 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.971 | — | 0.005 |
| Numba (parallel) | — | 0.774 | — | 2.684 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.687 | — | 1.202 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 2.048 | — |
| Parakeet (tiled, multicore) | — | 42.852 | — | 1.980 |
| Parakeet (tiled, 1T) | — | 57.901 | — | 0.475 |
| Parakeet (naive loop, 1T) | — | 71.119 | — | 0.280 |
| RDKit (C++ BulkTanimoto) | — | 364.253 | — | 0.374 |
| Numba (parallel) | — | 3.577 | — | 0.876 |
| SciPy (cdist jaccard) | — | 8,097.062 | — | 7.911 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.770 | 7.978 | 0.671 | 0.060 |
| Parakeet (par.map, multicore) | — | 1.696 | — | 5.403 |
| Parakeet (comprehension, multicore) | — | 1.494 | — | 4.406 |
| Parakeet (naive loop, 1T) | — | 15.953 | — | 2.643 |
| NumPy (batched SVD) | — | 27.366 | — | 0.035 |
| Biotite (batched f32) | — | 27.469 | — | 0.028 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 16.304 | — | 0.395 | — |
| PyTorch (scatter_add) | 0.846 | — | 0.028 | — |
| Parakeet (scatter, multicore) | — | 20.032 | — | 0.376 |
| Parakeet (scatter, 1T) | — | 30.423 | — | 0.255 |
| Parakeet (naive loop, 1T) | — | 19.930 | — | 0.260 |
| NumPy (6× bincount) | — | 38.541 | — | 0.039 |
| Numba (1T) | — | 7.735 | — | 0.300 |
| Numba (parallel) | — | 95.744 | — | 3.622 |
| PyTorch (scatter) | — | 17.156 | — | 0.024 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.209 | 1.363 | 0.535 | 0.389 |
| Parakeet (par.parfor) | 0.210 | 1.366 | 0.333 | 0.302 |
| Parakeet (NumPy) | 0.457 | 7.396 | 2.451 | 2.689 |
| PyTorch (torch.compile) | 0.078 | — | 1.824 | — |
| JAX (jit) | 0.240 | — | 0.321 | — |
| Parakeet (loop, 1T) | — | 10.972 | — | 0.322 |
| NumPy (broadcast) | — | 36.595 | — | 0.042 |
| Biotite (dihedral) | — | 45.648 | — | 0.051 |
| Numba (parallel) | — | 1.458 | — | 1.054 |
| PyTorch (vectorized) | — | 12.692 | — | 0.016 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.677 | — | 0.391 | — |
| Parakeet (filter_pairs) | 1.986 | — | 0.315 | — |
| PyTorch (cdist + nonzero) | 0.832 | — | 0.033 | — |
| Parakeet (cell list, multicore) | — | 1.759 | — | 0.810 |
| Parakeet (filtered comprehension) | — | 2.143 | — | 0.320 |
| Parakeet (par.filter_pairs) | — | 3.126 | — | 0.289 |
| Parakeet (loop, 1T) | — | 15.349 | — | 0.297 |
| SciPy (cKDTree.query_pairs) | — | 5.681 | — | 0.006 |
| Biotite (CellList) | — | 7.911 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 5.196 | — | 1.573 |
| SciPy (cdist full matrix) | — | 107.711 | — | 0.122 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.274 | 0.378 |
| Parakeet (traceback, multicore) | 1.609 | 0.635 |
| Parakeet (traceback, 1T) | 58.867 | 0.621 |
| Biopython (C PairwiseAligner) | 15.601 | 0.017 |
| Biotite (Cython align_optimal) | 24.133 | 0.026 |
| parasail (C SIMD) | 13.878 | 0.014 |
| Numba (parallel) | 1.459 | 1.461 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.726 | 0.622 |
| Parakeet (c, 1T) | 10.103 | 0.556 |
| minimap2 (mappy, multithreaded) | 101.302 | 0.113 |
| minimap2 (mappy, 1T) | 1,287.845 | 1.482 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 172.871 | 0.665 |
| Parakeet (read comprehension) | 169.081 | 0.744 |
| Parakeet (rolling loop, 1T) | 265.851 | 0.653 |
| Numba (parallel rolling) | 542.032 | 4.344 |
| Biotite (KmerAlphabet) | 6,244.052 | 11.424 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.797 | 0.819 |
| Parakeet (k-mer + EM, multicore) | 142.863 | 0.767 |
| Parakeet (rolling EC + EM, 1T) | 77.382 | 0.753 |
| salmon quant (C++ CLI, multithreaded) | 1,019.399 | 1.036 |
| minimap2 (mappy, multithreaded) + EM | 3,899.421 | 4.369 |
| Numba (parallel EC + EM) | 71.304 | 5.159 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.638 | 1.779 |
| Parakeet (1T) | 25.738 | 0.029 |
| Numba (parallel, 32T) | 12.346 | 13.472 |
| isovar (openvax Python) | 15,880.778 | 15.860 |
| Python (pure reference) | 2,577.552 | 2.613 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.13/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.961 | 0.671 |
| Parakeet (pandas, dense keys) | 4.029 | 1.116 |
| Parakeet (SeriesGroupBy .agg) | 4.134 | 0.830 |
| Parakeet (pandas, dynamic keys) | 70.616 | 1.103 |
| Parakeet (direct pd.DataFrame) | 81.733 | 0.088 |
| pandas (eager) | 30.776 | 0.040 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 66.117 | 0.914 |
| Parakeet (direct pd.DataFrame) | 70.574 | 0.099 |
| pandas (eager) | 17.756 | 0.025 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 17.097 | 1.200 |
| Parakeet (direct pd.DataFrame) | 29.173 | 0.038 |
| pandas (eager) | 9.144 | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.943 | 0.396 |
| Parakeet (direct pd.DataFrame) | 8.709 | 0.020 |
| pandas (eager) | 5.859 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.351 | 0.683 |
| Parakeet (direct pd.Series) | 17.377 | 0.014 |
| pandas (eager) | 33.100 | 0.046 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 29.466 | 0.645 |
| Parakeet (direct pd.Series) | 28.185 | 0.028 |
| pandas (eager) | 42.283 | 0.039 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.081 | 0.521 |
| pandas (eager, object str) | 19.537 | 0.033 |
| Parakeet (direct pd.Series Arrow) | 3.213 | 0.004 |
| pandas (eager, pyarrow str) | 21.341 | 0.025 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 17.637 | 0.932 |
| Parakeet (direct pd.Series Float64) | 17.505 | 0.025 |
| pandas (eager) | 31.035 | 0.051 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.780 | 0.481 |
| Parakeet (direct pd.DataFrame) | 10.328 | 0.011 |
| pandas (eager) | 28.263 | 0.040 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.624 | 0.291 |
| Python class + NumPy (eager) | 1.776 | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.727 | 0.409 |
| Parakeet (Alphabet LUT) | 1.282 | 0.553 |
| Parakeet (loop, 1T) | 2.978 | 0.309 |
| NumPy (broadcast) | 20.013 | 0.020 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.691 | 0.749 |
| Parakeet (comprehension) | 0.715 | 0.453 |
| Parakeet (par.* combinators) | 0.850 | 0.446 |
| Parakeet (par.map) | 0.641 | 0.513 |
| Parakeet (for loop) | 0.739 | 0.446 |
| Numba (parallel) | 0.343 | 1.356 |
| Faiss (IndexFlatL2) | 0.113 | 0.005 |
| SciPy (cKDTree) | 10.698 | 0.012 |
| scikit-learn (brute) | 1.197 | 0.026 |
| PyKeOps | 0.144 | 6.096 |
| PyTorch (cdist) | 0.533 | 0.031 |
| NumPy | 19.230 | 0.023 |
| JAX jit (blocked GEMM) | 0.959 | 0.286 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.412 | 0.549 |
| Parakeet (par.nn helpers) | 1.414 | 0.382 |
| Parakeet (comprehension) | 1.143 | 0.334 |
| Parakeet (par.* combinators) | 1.500 | 0.401 |
| Parakeet (for loop) | 4.189 | 0.363 |
| Numba (parallel) | 0.888 | 2.186 |
| PyKeOps | 0.301 | 5.808 |
| SciPy (cdist) | 2.752 | 0.010 |
| PyTorch (cdist) | 1.006 | 0.022 |
| NumPy | 19.411 | 0.024 |
| JAX jit (blocked GEMM) | 2.659 | 0.152 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.304 | 0.003 |
| Parakeet (comprehension) | 2.184 | 0.002 |
| Parakeet (par.* combinators) | 2.027 | 0.002 |
| Parakeet (par.map) | 1.968 | 0.002 |
| Parakeet (for loop) | 1.875 | 0.002 |
| Numba (parallel) | 4.888 | 0.004 |
| Faiss (IndexFlatL2) | 1.315 | 0.003 |
| SciPy (cKDTree) | 16.058 | 0.024 |
| scikit-learn (brute) | 18.809 | 0.022 |
| PyKeOps | 2.200 | 0.006 |
| PyTorch (cdist) | 2.083 | 0.020 |
| NumPy | 738.101 | 0.325 |
| JAX jit (blocked GEMM) | 7.123 | 0.189 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.857 | 0.011 |
| Parakeet (par.nn helpers) | 5.556 | 0.006 |
| Parakeet (comprehension) | 4.060 | 0.005 |
| Parakeet (par.* combinators) | 4.887 | 0.005 |
| Parakeet (for loop) | 23.175 | 0.021 |
| Numba (parallel) | 5.925 | 0.010 |
| PyKeOps | 4.664 | 0.019 |
| SciPy (cdist) | 103.921 | 0.087 |
| PyTorch (cdist) | 44.682 | 0.083 |
| NumPy | 394.178 | 1.476 |
| JAX jit (blocked GEMM) | 13.357 | 0.549 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.865 | 0.411 |
| Parakeet (par.nn helpers) | 2.602 | 0.384 |
| Parakeet (par.* combinators) | 14.393 | 1.097 |
| PyTorch SDPA | 0.567 | 0.006 |
| NumPy | 7.529 | 0.028 |
| JAX jit (causal SDPA) | 4.126 | 0.140 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.693 | 0.377 |
| Parakeet (par.nn helpers) | 2.513 | 0.391 |
| Parakeet (par.* combinators) | 16.888 | 0.322 |
| PyTorch (cross_entropy) | 0.550 | 0.004 |
| NumPy | 4.134 | 0.017 |
| JAX jit (blocked logsumexp) | 5.094 | 0.178 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.854 | 0.326 |
| Parakeet (comprehension) | 0.823 | 0.359 |
| Parakeet (NumPy broadcast) | 0.792 | 0.336 |
| Parakeet (for loop) | 0.787 | 0.322 |
| Numba (parallel) | 0.692 | 3.549 |
| Numba (serial) | 0.327 | 0.492 |
| PyTorch (scatter_add) | 0.999 | 0.007 |
| NumPy | 1.162 | 0.002 |
| JAX jit (segment sum) | 1.179 | 0.121 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.13 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`3a0029b95e28`](https://github.com/iskandr/parakeet/commit/3a0029b95e28eacf3cab1d325cf5039b3cfd39b6).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-KwrhEK3KDXdvs2qPbsZrmI) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-YQq5WQiBdtjBs7cxCyxEoP) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-89sMcSY7GDx4G7WkqHr3yQ) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-hrh66RbFuTzVxbs59g3XKO) · [index_networks](https://modal.com/apps/iskandr/main/ap-1YjauPcwsQWHcCnJ7Z55CY) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-ZuXa3wJyREzvMEL7cGnCiK) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-cNrd87rVkBXuPpg4M4OTYv) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-sVTJULyFp7NeOqoTPfWyNo) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-q8Y2ntvNb00Cm37qyQy1NA) · [torch_interop](https://modal.com/apps/iskandr/main/ap-vn4Nes4mbAUnoWXqgfZy0V) · [nanogpt](https://modal.com/apps/iskandr/main/ap-fDDxqiYdmyg0ilFt8wshDL) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-yaeyPeA5hbdsc5OFqS854Q)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-EzMIA7GiAnbAHH6NLoqRaP) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-1Yoe22CQMwC6Az7IYgWT3x) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-zZfluDdCp3VSbaMLm157xR) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-SdqNmUK6Mi3EHnLp9gcwrj) · [index_networks](https://modal.com/apps/iskandr/main/ap-Vprnow6mFoNMAAQUJgPaU7) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-wZjLQG3F1HAt7N3hL6jEZF) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-tkyW3ZoU9jxj4d9RT4qlo5) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-MyBLd1vjc9YuBt5qLS1Uok) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-yHRxayqM2kREXDOkibyGND) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-pvZ9PztUPZJ3N8zlyzsylk) · [torch_interop](https://modal.com/apps/iskandr/main/ap-yxvxMFPZYaHQ0yX1lPRe0H) · [nanogpt](https://modal.com/apps/iskandr/main/ap-vdrDBWUtRLKcPf5pQ7cnUj) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-wX8E7vgSyxSEznaJxdijmi)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.13/benchmarks)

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
| Parakeet (planned) | 0.243 | 0.649 | 0.887 | 0.489 |
| Parakeet (source order) | 214.072 | 17.970 | 1.292 | 0.216 |
| JAX jit (factored) | 0.367 | 0.781 | 0.305 | 0.254 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.214 | 0.674 | 0.602 | 0.199 |
| Parakeet (source order) | 0.840 | 0.487 | 0.386 | 0.177 |
| JAX jit (factored) | 0.360 | 0.212 | 0.215 | 0.080 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.233 | 0.617 | 0.612 | 0.213 |
| Parakeet (source order) | 1.065 | 0.875 | 0.480 | 0.195 |
| JAX jit (factored) | 0.304 | 0.453 | 0.172 | 0.068 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.308 | 3.064 | 0.546 | 0.673 |
| JAX jit (sorted segment reductions) | 0.507 | 5.653 | 0.286 | 0.472 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.665 | 1.464 | 0.385 | 0.546 |
| JAX jit (rolling hyperplanes) | 2.908 | 3.958 | 0.209 | 0.402 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.916 | 1.424 | 0.322 | 0.376 |
| Parakeet (Arrow input) | 4.756 | 5.096 | 0.225 | 0.182 |
| pandas Categorical | — | 0.057 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.191 | 2.203 | 0.185 | 0.161 |
| JAX jit (static dictionary) | 0.157 | 0.254 | 0.079 | 0.073 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.227 | 1.454 | 0.278 | 0.572 |
| JAX jit (packed gather) | 0.157 | 1.232 | 0.096 | 0.201 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 2.281 | 27.697 | 0.004 | 0.652 |
| PyTorch eager | 0.603 | 3.839 | 0.001 | 0.034 |
| torch.compile | 0.587 | 0.900 | 1.652 | 2.689 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 9.089 | 1.713 | 2.201 | 0.580 |
| PyTorch eager | 0.082 | 0.331 | 0.171 | 0.057 |
| torch.compile | 0.172 | 0.290 | 6.854 | 24.499 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.459 | 2.516 | 1.617 | 0.835 |
| xarray with CuPy | 0.413 | — | 0.314 | — |
| xarray with NumPy | — | 4.043 | — | 0.008 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.554 | 4.162 | 0.622 | 0.387 |
| CuPy sparse | 0.776 | — | 12.833 | — |
| SciPy sparse | — | 10.719 | — | 0.021 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.895 | 2.828 | 0.744 | 0.455 |
| CuPy | 2.354 | — | 8.575 | — |
| Parakeet (Arrow batch to result) | 4.969 | 3.788 | 0.006 | 0.004 |
| NumPy | — | 0.736 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.28.14/benchmarks/local_containers.py)

<!-- measurements local_containers -->
<!-- end measurements -->
