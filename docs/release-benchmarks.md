# Release benchmarks

<a id="overview"></a>

Parakeet v1.28.12 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.28.12) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 30.291 | 396.875 | 0.670 | 1.132 |
| Parakeet (comprehension) | 30.301 | 417.568 | 0.582 | 0.803 |
| Parakeet (par.* combinators) | 32.521 | 406.055 | 0.593 | 0.786 |
| Parakeet (par.map) | 30.299 | 428.500 | 0.232 | 0.801 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.214 | — | 0.210 | — |
| torch.compile | 19.308 | — | 5.286 | — |
| torch.compile (broadcast) | 79.679 | — | 6.835 | — |
| JAX jit | 130.385 | — | 0.310 | — |
| JAX jit (blocked GEMM) | 24.840 | 680.899 | 1.899 | 1.158 |
| Faiss (IndexFlatL2) | 17.767 | 1,108.214 | 0.088 | 1.260 |
| PyKeOps | 42.742 | 1,232.698 | 0.147 | 6.607 |
| Numba (parallel) | — | 1,559.257 | — | 2.881 |
| SciPy (cKDTree) | — | 8,301.170 | — | 9.332 |
| scikit-learn (brute) | — | 12,037.173 | — | 12.104 |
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
| Parakeet (NumPy style) · untiled | 6.410 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.145 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.420 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.159 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.183 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.208 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.197 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.221 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.248 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.445 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.324 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.451 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.273 | 1,796.455 | 1.874 | 2.282 |
| Parakeet (par.nn helpers) | 68.341 | 1,784.637 | 0.331 | 2.095 |
| Parakeet (comprehension) | 68.167 | 1,586.353 | 0.996 | 1.862 |
| Parakeet (par.* combinators) | 68.350 | 1,781.783 | 0.333 | 2.086 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.703 | — | 0.093 | — |
| torch.compile | 37.409 | — | 3.731 | — |
| torch.compile (broadcast) | 98.301 | — | 3.009 | — |
| JAX jit | 149.849 | — | 7.150 | — |
| JAX jit (blocked GEMM) | 50.330 | 4,335.640 | 1.559 | 5.783 |
| PyKeOps | 46.636 | 2,239.431 | 0.135 | 7.146 |
| Numba (parallel) | — | 2,254.295 | — | 3.990 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.857 | 2,694.740 | 2.260 | 2.989 |
| Parakeet (par.nn helpers) | 27.888 | 2,704.893 | 0.342 | 2.993 |
| Parakeet (par.* combinators) | 46.407 | 5,578.110 | 2.844 | 6.649 |
| CuPy | 126.583 | — | 5.308 | — |
| PyTorch SDPA | 14.109 | 160.449 | 0.062 | 0.192 |
| torch.compile | 14.082 | — | 0.104 | — |
| JAX jit | 23.622 | — | 3.378 | — |
| JAX jit (causal SDPA) | 23.621 | 1,834.691 | 0.490 | 1.874 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.408 | 11.111 | 0.411 | 0.397 |
| Parakeet (comprehension) | 13.424 | 13.570 | 0.371 | 0.281 |
| Parakeet (NumPy broadcast) | 13.430 | 14.573 | 0.273 | 0.280 |
| Parakeet (for loop) | 13.424 | 16.885 | 0.307 | 0.275 |
| CuPy | 26.345 | — | 0.846 | — |
| PyTorch (scatter_add) | 26.326 | 71.574 | 0.062 | 0.081 |
| torch.compile | 13.208 | — | 0.815 | — |
| JAX jit | 13.001 | — | 0.150 | — |
| JAX jit (segment sum) | 25.178 | 57.751 | 0.140 | 0.156 |
| Numba (parallel) | — | 13.289 | — | 2.158 |
| Numba (serial) | — | 42.935 | — | 0.391 |
| NumPy | — | 126.210 | — | 0.128 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 13.343 | 0.725 |
| Parakeet (pure BFS, multicore) | 10.336 | 0.775 |
| Parakeet (BFS->DFS, 1T) | 15.047 | 0.790 |
| Parakeet (BFS->DFS, multicore) | 11.579 | 0.853 |
| scikit-learn (HistGB) | 65.419 | 0.105 |
| LightGBM (1 tree) | 4.921 | 0.032 |
| XGBoost (hist, 1 tree) | 3.342 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 5.745 | 0.007 |
| Parakeet (pure BFS, multicore) | 6.476 | 0.006 |
| Parakeet (BFS->DFS, 1T) | 6.317 | 0.007 |
| Parakeet (BFS->DFS, multicore) | 5.926 | 0.006 |
| scikit-learn (HistGB) | 48.656 | 0.063 |
| LightGBM (1 tree) | 6.188 | 0.026 |
| XGBoost (hist, 1 tree) | 2.993 | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.176 | 9,516.867 | 1.455 | 9.912 |
| Parakeet (par.nn helpers) | 38.304 | 9,447.590 | 0.236 | 11.131 |
| Parakeet (par.* combinators) | 89.237 | 160,954.999 | 1.550 | 162.460 |
| CuPy | 77.455 | — | 0.594 | — |
| PyTorch (cross_entropy) | 21.211 | 705.706 | 0.021 | 0.807 |
| torch.compile | 13.847 | — | 1.597 | — |
| JAX jit | 16.304 | — | 4.818 | — |
| JAX jit (blocked logsumexp) | 22.986 | 1,552.289 | 1.125 | 1.793 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, gradients and Adam update. Compare FP32 and TF32 rows separately. The functional and module variants train the same model at each size. The tuned JAX arm combines Q/K/V projections, uses causal SDPA, and donates optimizer buffers.

The first-step check compares the applied gradient and parameter delta for every parameter against eager PyTorch FP32 on the same batch. The table reports whole-model RMS update differences. An outlier leaf exceeded its raw per-leaf update tolerance. The JSON records its worst coordinate, both gradients and updates, the acceptable range from propagating gradient error through Adam, and the largest deviation from the Adam formula on each framework’s applied gradient. All three model sizes passed the gradient, whole-model update and optimizer checks on both devices. For medium TF32, the worst final layer-normalization gain coordinate had gradients of −1.89 × 10⁻⁷ (eager PyTorch FP32) and +2.59 × 10⁻⁸ (tuned JAX). The corresponding updates were +0.00285 and −0.00216. Later training trajectories can diverge from these early precision differences.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.172 | 19.266 | 0.654 | 0.129 | 0 | 0 | — |
| Parakeet functional FP32 | 4.714 | 28.279 | 14.415 | 8.422 | 6e-08 | 1.1e-07 | 82 |
| Parakeet functional TF32 | 3.929 | — | 10.609 | — | 7.6e-05 | — | 96 |
| Parakeet nn.Module TF32 | 5.056 | — | 12.560 | — | 7.7e-05 | — | 112 |
| torch.compile FP32 | 3.516 | 12.057 | 17.096 | 23.568 | 9.2e-08 | 6.4e-08 | — |
| torch.compile TF32 | 2.851 | — | 6.020 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 2.973 | — | 9.980 | — | 6.9e-05 | — | — |
| JAX jit FP32 | 2.674 | 23.504 | 39.162 | 1.391 | 1.2e-07 | 1e-07 | — |
| JAX jit TF32 | 2.345 | — | 13.300 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.050 | 22.995 | 10.030 | 0.550 | 1.2e-07 | 9e-08 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.676 | — | 5.183 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 35.350 | — | 7.831 | — | 1.1e-07 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.769 | 152.956 | 0.029 | 0.424 | 0 | 0 | — |
| Parakeet functional FP32 | 24.761 | 219.112 | 27.004 | 21.706 | 2e-07 | 2.1e-07 | 149 |
| Parakeet functional TF32 | 8.916 | — | 22.271 | — | 7.9e-05 | — | 178 |
| Parakeet nn.Module TF32 | 10.110 | — | 27.173 | — | 7.8e-05 | — | 208 |
| torch.compile FP32 | 8.446 | 112.651 | 18.014 | 13.328 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.743 | — | 14.628 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.952 | — | 14.028 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 10.875 | 201.219 | 53.064 | 0.917 | 1.7e-07 | 1.8e-07 | — |
| JAX jit TF32 | 5.793 | — | 17.771 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.367 | 199.016 | 15.486 | 0.847 | 1.7e-07 | 1.9e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.878 | — | 7.160 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 239.297 | — | 20.093 | — | 1.9e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.401 | 906.817 | 0.067 | 1.470 | 0 | 0 | — |
| Parakeet functional FP32 | 107.446 | 991.206 | 60.159 | 41.302 | 2.5e-07 | 1.5e-07 | 216 |
| Parakeet functional TF32 | 31.503 | — | 50.196 | — | 8.1e-05 (4 outlier leaves) | — | 307 |
| Parakeet nn.Module TF32 | 35.668 | — | 60.422 | — | 8.2e-05 (4 outlier leaves) | — | 351 |
| torch.compile FP32 | 45.060 | 476.720 | 27.277 | 21.770 | 1.8e-07 | 1e-07 | — |
| torch.compile TF32 | 15.712 | — | 28.035 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 22.969 | — | 0.038 | — | 8.1e-05 (6 outlier leaves) | — | — |
| JAX jit FP32 | 46.313 | 784.991 | 52.886 | 2.748 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.479 | — | 20.308 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.676 | 832.278 | 18.023 | 1.611 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.654 | — | 8.611 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,007.653 | — | 38.495 | — | 1.5e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.28.12/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.793 | 0.545 |
| Parakeet TF32 PTX | 10.342 | 24.349 |
| Parakeet TF32 NVRTC | 8.278 | 22.562 |
| Parakeet TF32 nvcc | 8.484 | 22.745 |
| torch.compile FP32 | 8.221 | 12.057 |
| torch.compile TF32 | 3.906 | 7.461 |
| torch.compile SDPA TF32 | 4.021 | 6.838 |
| JAX jit FP32 | 9.796 | 50.847 |
| JAX jit TF32 | 5.740 | 16.528 |
| JAX tuned (QKV + SDPA) FP32 | 8.346 | 15.100 |
| JAX tuned (QKV + SDPA) TF32 | 4.063 | 6.550 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.544 | 944.470 | 0.446 | 2.283 |
| Parakeet (2D comprehension) | 24.980 | 855.071 | 0.302 | 1.043 |
| PyTorch (CUDA eager) | 316.538 | — | 0.397 | — |
| PyTorch (CUDA torch.compile) | 16.232 | — | 101.877 | — |
| JAX (CUDA jit) | 26.339 | — | 4.848 | — |
| Numba (parallel) | — | 798.112 | — | 1.623 |
| PyTorch (shifted stencil) | — | 11,532.131 | — | 12.411 |
| JAX (jit shifted stencil) | — | 1,470.516 | — | 2.020 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 55.394 | 609.271 | 2.010 | 0.990 |
| Parakeet (online parfor, O(N) mem) | 1,169.869 | 907.971 | 1.478 | 1.115 |
| PyTorch (CUDA eager) | 48.363 | — | 0.291 | — |
| PyTorch (CUDA torch.compile) | 16.093 | — | 22.228 | — |
| JAX (CUDA jit) | 12.148 | — | 3.820 | — |
| SciPy (cdist + logsumexp) | — | 11,599.966 | — | 11.606 |
| Numba (parallel online) | — | 1,009.881 | — | 2.670 |
| PyTorch (cdist + logsumexp) | — | 2,059.497 | — | 2.114 |
| JAX (jit + logsumexp) | — | 751.219 | — | 0.955 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.335 | 539.130 | 0.263 | 0.713 |
| Parakeet (NumPy vectorized) | 9.584 | 555.819 | 0.467 | 0.859 |
| PyTorch (CUDA eager) | 907.986 | — | 0.908 | — |
| JAX (CUDA jit) | 35.937 | — | 0.181 | — |
| NumPy (vectorized RK4) | — | 30,916.508 | — | 28.656 |
| Numba (parallel) | — | 515.321 | — | 1.039 |
| PyTorch (vectorized RK4) | — | 6,056.769 | — | 6.430 |
| JAX (jit + fori_loop) | — | 3,961.840 | — | 3.958 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,189.660 | 131.314 | 1.469 | 0.397 |
| Parakeet (par.value_and_grad) | 76.860 | 769.828 | 0.771 | 1.029 |
| Parakeet (closed-form grad) | 73.354 | 737.235 | 0.759 | 1.051 |
| PyTorch (CUDA autograd) | 36.687 | — | 0.244 | — |
| JAX (CUDA jit + value_and_grad) | 32.680 | — | 0.402 | — |
| NumPy (vectorized GD) | — | 531.749 | — | 0.628 |
| Numba (parallel) | — | 175.173 | — | 1.214 |
| PyTorch (autograd GD) | — | 4,341.817 | — | 4.825 |
| JAX (jit + value_and_grad) | — | 3,151.189 | — | 3.153 |
| scikit-learn (L-BFGS solver) | — | 165.829 | — | 0.307 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.101 | 25.877 | 0.336 | 0.495 |
| JAX (sorted segment sum) | 6.570 | — | 0.173 | — |
| Parakeet (comprehension) | — | 17.529 | — | 0.243 |
| Parakeet (loop, 1T) | — | 19.914 | — | 0.243 |
| SciPy (scipy.sparse CSR) | — | 42.631 | — | 0.044 |
| Numba (parallel) | — | 33.214 | — | 1.070 |
| PyTorch (sparse CSR mm) | — | 22.943 | — | 0.055 |
| JAX (jit segment_sum) | — | 132.469 | — | 0.328 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.434 | 1.664 | 0.317 | 0.203 |
| JAX (batched anti-diagonals) | 3.780 | — | 0.141 | — |
| Parakeet (loop, 1T) | — | 29.571 | — | 0.201 |
| Numba (parallel) | — | 1.993 | — | 0.844 |
| NumPy (anti-diagonal batched) | — | 926.505 | — | 0.935 |
| PyTorch (anti-diagonal batched) | — | 114.450 | — | 0.147 |
| JAX (vmap + lax.scan) | — | 42.302 | — | 0.327 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.074 | 2.158 | 0.374 | 0.224 |
| JAX (jit + lax.scan) | 2.970 | 31.100 | 0.138 | 0.177 |
| NumPy (batched vectorized) | — | 352.005 | — | 0.364 |
| Numba (parallel) | — | 2.151 | — | 1.295 |
| PyTorch (batched vectorized) | — | 38.001 | — | 0.052 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.253 | 8.246 | 0.340 | 1.804 |
| Parakeet (par.map) | 0.262 | — | 0.260 | — |
| Parakeet (comprehension) | 0.245 | 8.066 | 0.251 | 0.159 |
| PyTorch (torch.compile) | 0.112 | — | 3.032 | — |
| PyTorch (eager) | 0.637 | — | 0.060 | — |
| JAX (jit) | 0.251 | — | 0.173 | — |
| Parakeet (par operators) | — | 8.801 | — | 0.173 |
| Parakeet (loop, 1T) | — | 8.919 | — | 0.169 |
| NumPy (broadcast) | — | 95.306 | — | 0.109 |
| Numba (parallel) | — | 3.421 | — | 0.774 |
| Numba (1T) | — | 75.986 | — | 0.278 |
| PyTorch (CPU) | — | 15.118 | — | 0.058 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.183 | — | 0.249 | — |
| Parakeet (comprehension) | 0.194 | 3.503 | 0.258 | 0.875 |
| JAX (jit) | 3.418 | — | 0.111 | — |
| Parakeet (par operators) | — | 3.532 | — | 0.180 |
| Parakeet (loop, 1T) | — | 78.704 | — | 0.595 |
| NumPy (vectorized) | — | 913.467 | — | 0.762 |
| Numba (parallel) | — | 6.152 | — | 0.558 |
| Numba (1T) | — | 76.849 | — | 0.235 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 1.747 | — | 0.251 | — |
| Parakeet (NumPy) | 1.977 | 17.784 | 1.720 | 0.462 |
| Parakeet (comprehension) | 7.099 | 4.267 | 1.762 | 0.214 |
| PyTorch (torch.compile) | 0.417 | — | 1.112 | — |
| JAX (jit) | 0.367 | — | 1.580 | — |
| Parakeet (par operators) | — | 2.426 | — | 0.190 |
| Parakeet (loop, 1T) | — | 50.045 | — | 0.232 |
| NumPy (broadcast) | — | 728.350 | — | 0.760 |
| Numba (parallel) | — | 3.143 | — | 0.419 |
| PyTorch (broadcast) | — | 73.013 | — | 0.075 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.788 | 12.557 | 0.469 | 0.332 |
| Parakeet (par.parfor) | 24.234 | — | 0.290 | — |
| Parakeet (comprehension) | 0.736 | 13.988 | 0.304 | 0.286 |
| PyTorch (torch.compile) | 0.234 | — | 3.286 | — |
| JAX (jit) | 1.688 | — | 0.084 | — |
| Parakeet (par operators) | — | 7.946 | — | 0.250 |
| Parakeet (loop, 1T) | — | 79.947 | — | 0.298 |
| NumPy (slicing) | — | 23.569 | — | 0.025 |
| Numba (parallel) | — | 7.836 | — | 0.388 |
| PyTorch (conv2d) | — | 195.215 | — | 0.231 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.414 | — | 0.248 | — |
| JAX (associative_scan) | 0.674 | — | 1.568 | — |
| Parakeet (parallel scan) | — | 13.664 | — | 0.170 |
| Parakeet (SciPy lfilter) | — | 12.566 | — | 0.202 |
| Parakeet (1T) | — | 29.349 | — | 0.188 |
| SciPy (lfilter) | — | 55.996 | — | 0.059 |
| Numba (1T) | — | 22.385 | — | 0.146 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 3.364 | 13.231 | 0.731 | 0.444 |
| Parakeet (comprehension) | 3.364 | 13.426 | 0.693 | 0.455 |
| PyTorch (torch.compile) | 0.406 | — | 1.804 | — |
| JAX (jit) | 0.800 | — | 0.457 | — |
| Parakeet (loop, 1T) | — | 241.252 | — | 0.595 |
| NumPy (matmul + add.at) | — | 112.931 | — | 0.115 |
| Numba (parallel) | — | 11.391 | — | 2.452 |
| PyTorch (cdist + scatter) | — | 14.225 | — | 0.041 |
| scikit-learn (KMeans, 1 iter) | — | 46.273 | — | 0.091 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.28.12/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 0.868 | — | 0.701 |
| Parakeet (Myers, 1T) | — | 4.679 | — | 0.252 |
| Parakeet (naive DP, multicore) | — | 4.579 | — | 0.279 |
| edlib (C++ Myers) | — | 7.706 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.161 | — | 0.005 |
| Numba (parallel) | — | 0.968 | — | 2.851 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 3.969 | — | 1.335 | — |
| PyTorch (torch.compile float32) | 0.632 | — | 2.505 | — |
| Parakeet (tiled, multicore) | — | 28.820 | — | 2.417 |
| Parakeet (tiled, 1T) | — | 63.180 | — | 0.488 |
| Parakeet (naive loop, 1T) | — | 73.302 | — | 0.415 |
| RDKit (C++ BulkTanimoto) | — | 323.239 | — | 0.330 |
| Numba (parallel) | — | 4.035 | — | 1.037 |
| SciPy (cdist jaccard) | — | 7,890.742 | — | 7.917 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.694 | 8.057 | 0.770 | 0.087 |
| Parakeet (par.map, multicore) | — | 1.435 | — | 5.315 |
| Parakeet (comprehension, multicore) | — | 1.430 | — | 4.423 |
| Parakeet (naive loop, 1T) | — | 16.821 | — | 2.759 |
| NumPy (batched SVD) | — | 27.028 | — | 0.032 |
| Biotite (batched f32) | — | 27.443 | — | 0.040 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 19.543 | — | 0.463 | — |
| PyTorch (scatter_add) | 0.765 | — | 0.037 | — |
| Parakeet (scatter, multicore) | — | 24.512 | — | 0.386 |
| Parakeet (scatter, 1T) | — | 19.202 | — | 0.271 |
| Parakeet (naive loop, 1T) | — | 19.857 | — | 0.275 |
| NumPy (6× bincount) | — | 37.920 | — | 0.037 |
| Numba (1T) | — | 8.316 | — | 0.290 |
| Numba (parallel) | — | 87.869 | — | 3.708 |
| PyTorch (scatter) | — | 19.529 | — | 0.033 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.242 | 1.425 | 0.590 | 0.387 |
| Parakeet (par.parfor) | 0.234 | 1.381 | 0.382 | 0.325 |
| Parakeet (NumPy) | 0.409 | 7.331 | 2.821 | 2.573 |
| PyTorch (torch.compile) | 0.081 | — | 2.154 | — |
| JAX (jit) | 0.205 | — | 0.428 | — |
| Parakeet (loop, 1T) | — | 10.699 | — | 0.331 |
| NumPy (broadcast) | — | 33.267 | — | 0.035 |
| Biotite (dihedral) | — | 43.836 | — | 0.044 |
| Numba (parallel) | — | 1.388 | — | 1.123 |
| PyTorch (vectorized) | — | 14.036 | — | 0.042 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.209 | — | 0.443 | — |
| Parakeet (filter_pairs) | 1.651 | — | 0.347 | — |
| PyTorch (cdist + nonzero) | 0.846 | — | 0.044 | — |
| Parakeet (cell list, multicore) | — | 1.762 | — | 0.813 |
| Parakeet (filtered comprehension) | — | 2.404 | — | 0.335 |
| Parakeet (par.filter_pairs) | — | 3.848 | — | 0.308 |
| Parakeet (loop, 1T) | — | 15.829 | — | 0.443 |
| SciPy (cKDTree.query_pairs) | — | 5.795 | — | 0.010 |
| Biotite (CellList) | — | 7.921 | — | 0.008 |
| Numba (parallel O(N^2)) | — | 5.543 | — | 1.569 |
| SciPy (cdist full matrix) | — | 123.430 | — | 0.128 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.525 | 0.384 |
| Parakeet (traceback, multicore) | 1.601 | 0.664 |
| Parakeet (traceback, 1T) | 15.422 | 0.595 |
| Biopython (C PairwiseAligner) | 15.803 | 0.018 |
| Biotite (Cython align_optimal) | 25.151 | 0.026 |
| parasail (C SIMD) | 12.961 | 0.013 |
| Numba (parallel) | 1.546 | 1.682 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.956 | 0.653 |
| Parakeet (c, 1T) | 9.976 | 0.576 |
| minimap2 (mappy, multithreaded) | 118.958 | 0.115 |
| minimap2 (mappy, 1T) | 1,300.217 | 1.540 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 211.692 | 0.700 |
| Parakeet (read comprehension) | 211.548 | 0.788 |
| Parakeet (rolling loop, 1T) | 310.402 | 0.709 |
| Numba (parallel rolling) | 559.919 | 4.856 |
| Biotite (KmerAlphabet) | 6,965.182 | 12.638 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 10.029 | 0.927 |
| Parakeet (k-mer + EM, multicore) | 156.445 | 0.794 |
| Parakeet (rolling EC + EM, 1T) | 90.082 | 0.808 |
| salmon quant (C++ CLI, multithreaded) | 828.855 | 0.797 |
| minimap2 (mappy, multithreaded) + EM | 4,576.692 | 4.821 |
| Numba (parallel EC + EM) | 82.340 | 5.870 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.580 | 2.114 |
| Parakeet (1T) | 29.201 | 0.031 |
| Numba (parallel, 32T) | 13.210 | 15.613 |
| isovar (openvax Python) | 15,924.769 | 15.903 |
| Python (pure reference) | 2,545.485 | 2.546 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.28.12/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.706 | 0.508 |
| Parakeet (pandas, dense keys) | 3.107 | 0.846 |
| Parakeet (SeriesGroupBy .agg) | 3.123 | 0.546 |
| Parakeet (pandas, dynamic keys) | 56.940 | 0.778 |
| Parakeet (direct pd.DataFrame) | 50.837 | 0.049 |
| pandas (eager) | 19.985 | 0.022 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 51.267 | 0.634 |
| Parakeet (direct pd.DataFrame) | 59.627 | 0.072 |
| pandas (eager) | 11.571 | 0.026 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 12.579 | 0.810 |
| Parakeet (direct pd.DataFrame) | 17.177 | 0.025 |
| pandas (eager) | 6.289 | 0.010 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.190 | 0.293 |
| Parakeet (direct pd.DataFrame) | 5.457 | 0.007 |
| pandas (eager) | 4.221 | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.000 | 0.422 |
| Parakeet (direct pd.Series) | 3.698 | 0.003 |
| pandas (eager) | 17.423 | 0.028 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 21.735 | 0.408 |
| Parakeet (direct pd.Series) | 6.952 | 0.020 |
| pandas (eager) | 21.694 | 0.026 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.377 | 0.343 |
| pandas (eager, object str) | 14.651 | 0.019 |
| Parakeet (direct pd.Series Arrow) | 1.901 | 0.002 |
| pandas (eager, pyarrow str) | 14.860 | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 9.085 | 0.534 |
| Parakeet (direct pd.Series Float64) | 10.329 | 0.011 |
| pandas (eager) | 22.380 | 0.025 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 3.714 | 0.307 |
| Parakeet (direct pd.DataFrame) | 6.329 | 0.007 |
| pandas (eager) | 19.922 | 0.025 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.412 | 0.181 |
| Python class + NumPy (eager) | 1.198 | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.020 | 0.153 |
| Parakeet (Alphabet LUT) | 0.937 | 0.148 |
| Parakeet (loop, 1T) | 1.011 | 0.111 |
| NumPy (broadcast) | 12.330 | 0.013 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.593 | 0.567 |
| Parakeet (comprehension) | 0.576 | 0.361 |
| Parakeet (par.* combinators) | 0.587 | 0.373 |
| Parakeet (par.map) | 0.588 | 0.343 |
| Parakeet (for loop) | 0.653 | 0.352 |
| Numba (parallel) | 0.350 | 1.077 |
| Faiss (IndexFlatL2) | 0.055 | 0.004 |
| SciPy (cKDTree) | 7.839 | 0.009 |
| scikit-learn (brute) | 1.126 | 0.022 |
| PyKeOps | 0.075 | 4.694 |
| PyTorch (cdist) | 0.399 | 0.016 |
| NumPy | 13.906 | 0.016 |
| JAX jit (blocked GEMM) | 0.579 | 0.218 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.512 | 0.460 |
| Parakeet (par.nn helpers) | 1.450 | 0.294 |
| Parakeet (comprehension) | 0.887 | 0.264 |
| Parakeet (par.* combinators) | 1.318 | 0.300 |
| Parakeet (for loop) | 3.430 | 0.304 |
| Numba (parallel) | 0.710 | 1.674 |
| PyKeOps | 0.170 | 4.733 |
| SciPy (cdist) | 1.279 | 0.012 |
| PyTorch (cdist) | 0.694 | 0.007 |
| NumPy | 15.215 | 0.014 |
| JAX jit (blocked GEMM) | 1.941 | 0.095 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.770 | 0.003 |
| Parakeet (comprehension) | 1.664 | 0.002 |
| Parakeet (par.* combinators) | 1.659 | 0.002 |
| Parakeet (par.map) | 1.515 | 0.001 |
| Parakeet (for loop) | 1.458 | 0.002 |
| Numba (parallel) | 3.978 | 0.004 |
| Faiss (IndexFlatL2) | 0.791 | 0.004 |
| SciPy (cKDTree) | 13.216 | 0.020 |
| scikit-learn (brute) | 16.584 | 0.018 |
| PyKeOps | 2.158 | 0.006 |
| PyTorch (cdist) | 6.764 | 0.020 |
| NumPy | 284.480 | 0.294 |
| JAX jit (blocked GEMM) | 5.167 | 0.096 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.597 | 0.005 |
| Parakeet (par.nn helpers) | 4.517 | 0.004 |
| Parakeet (comprehension) | 3.246 | 0.003 |
| Parakeet (par.* combinators) | 4.407 | 0.004 |
| Parakeet (for loop) | 20.670 | 0.019 |
| Numba (parallel) | 5.883 | 0.009 |
| PyKeOps | 4.058 | 0.007 |
| SciPy (cdist) | 87.880 | 0.082 |
| PyTorch (cdist) | 33.577 | 0.046 |
| NumPy | 329.016 | 0.315 |
| JAX jit (blocked GEMM) | 11.708 | 0.135 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.018 | 0.288 |
| Parakeet (par.nn helpers) | 1.895 | 0.288 |
| Parakeet (par.* combinators) | 10.154 | 0.890 |
| PyTorch SDPA | 0.360 | 0.005 |
| NumPy | 6.477 | 0.013 |
| JAX jit (causal SDPA) | 4.147 | 0.104 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.062 | 0.277 |
| Parakeet (par.nn helpers) | 2.147 | 0.277 |
| Parakeet (par.* combinators) | 26.551 | 0.272 |
| PyTorch (cross_entropy) | 0.369 | 0.004 |
| NumPy | 3.521 | 0.010 |
| JAX jit (blocked logsumexp) | 3.439 | 0.146 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.769 | 0.259 |
| Parakeet (comprehension) | 0.728 | 0.257 |
| Parakeet (NumPy broadcast) | 0.760 | 0.258 |
| Parakeet (for loop) | 0.681 | 0.253 |
| Numba (parallel) | 0.729 | 2.236 |
| Numba (serial) | 0.251 | 0.375 |
| PyTorch (scatter_add) | 0.431 | 0.001 |
| NumPy | 0.680 | 0.001 |
| JAX jit (segment sum) | 0.761 | 0.089 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

Each worker checked out the measured v1.28.12 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`d28b183260b7`](https://github.com/iskandr/parakeet/commit/d28b183260b76d3d9b5fab8b157bd27886a705f9).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-ywzXXIyysRgzWVEW2yzBcD) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-lHAakUJOBA6LzJqjzQ1M29) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-aPzkJo428vLIPXPIEA077F) · [index_networks](https://modal.com/apps/iskandr/main/ap-A7PdtmnQor95NMDULO6GLp) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-tw4uNgwzMmct6GsBkjQxHU) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-uXqqGAAH7WgBWd18KXf55l) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-3OC5sK6bYORX760ASEx5Fp) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-lKaWFQJonlmPwFXTq2KJJo) · [torch_interop](https://modal.com/apps/iskandr/main/ap-8d2pgvS5lvkabW2fJFXgNY) · [nanogpt](https://modal.com/apps/iskandr/main/ap-PKcvRZWcPKtRpxDgy6pGJZ) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-7AhA8WxebETqtTBSmyjSlC)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-ZRYo9ejHUKa7LWGk0E8HI5) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-WbA2WozvSg2qWtMJZqzOeW) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-DoDqYUBgWgQOujIGerazvM) · [index_networks](https://modal.com/apps/iskandr/main/ap-JnL2obgSKt7melTMjT7LLU) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-GesiukjxPmpZcSNKxCx8wm) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-vW6kVgxwpANrr2qgFjZMNI) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-A26smKgiud1HtJE0x01uMh) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-v1p1EmXAsvlvqxO6n0skOZ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-eFfu7jAeor6dPGXI0aRdyD) · [torch_interop](https://modal.com/apps/iskandr/main/ap-DSQsiGjFNT0FnQbz5tBlFV) · [nanogpt](https://modal.com/apps/iskandr/main/ap-pJZtQAupIESiNBGM5mYMJL) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-bm7x9FBmYfnQwzSuw5JQkw)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.28.12/benchmarks)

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
| Parakeet (planned) | 0.191 | 0.671 | 0.620 | 0.490 |
| Parakeet (source order) | 213.641 | 24.254 | 1.024 | 0.222 |
| JAX jit (factored) | 0.183 | 0.706 | 0.174 | 0.158 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.180 | 0.663 | 0.432 | 0.210 |
| Parakeet (source order) | 0.800 | 0.527 | 0.304 | 0.182 |
| JAX jit (factored) | 0.198 | 0.189 | 0.130 | 0.095 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.144 | 0.608 | 0.437 | 0.239 |
| Parakeet (source order) | 0.849 | 1.018 | 0.331 | 0.217 |
| JAX jit (factored) | 0.163 | 0.540 | 0.104 | 0.074 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.324 | 4.834 | 0.550 | 0.668 |
| JAX jit (sorted segment reductions) | 0.463 | 6.051 | 0.311 | 0.497 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.609 | 1.487 | 0.477 | 0.549 |
| JAX jit (rolling hyperplanes) | 2.948 | 4.202 | 0.258 | 0.400 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.748 | 1.662 | 0.511 | 0.546 |
| Parakeet (Arrow input) | 6.066 | 5.376 | 0.360 | 0.228 |
| pandas Categorical | — | 0.065 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.291 | 1.086 | 0.288 | 0.185 |
| JAX jit (static dictionary) | 0.284 | 0.372 | 0.144 | 0.122 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.432 | 0.787 | 0.659 | 0.474 |
| JAX jit (packed gather) | 0.278 | 0.668 | 0.172 | 0.140 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.581 | 10.998 | 0.004 | 0.403 |
| PyTorch eager | 0.395 | 1.846 | 0.002 | 0.004 |
| torch.compile | 0.399 | 0.295 | 1.393 | 1.558 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.659 | 1.548 | 1.884 | 0.413 |
| PyTorch eager | 0.069 | 0.106 | 0.152 | 0.025 |
| torch.compile | 0.109 | 0.134 | 4.998 | 12.780 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.501 | 2.020 | 1.661 | 0.791 |
| xarray with CuPy | 0.424 | — | 0.331 | — |
| xarray with NumPy | — | 3.703 | — | 0.006 |

<!-- end measurements -->
