# Release benchmarks

<a id="overview"></a>

Parakeet v1.31.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.31.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.593 | 423.288 | 0.635 | 1.086 |
| Parakeet (comprehension) | 29.608 | 431.008 | 0.542 | 0.873 |
| Parakeet (par.* combinators) | 31.571 | 417.028 | 0.538 | 0.809 |
| Parakeet (par.map) | 29.603 | 430.467 | 0.223 | 0.824 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.287 | — | 0.206 | — |
| torch.compile | 17.294 | — | 4.762 | — |
| torch.compile (broadcast) | 73.468 | — | 6.660 | — |
| JAX jit | 130.255 | — | 0.331 | — |
| JAX jit (blocked GEMM) | 24.441 | 773.949 | 1.759 | 1.678 |
| Faiss (IndexFlatL2) | 18.358 | 1,405.744 | 0.094 | 1.461 |
| PyKeOps | 42.685 | 1,213.289 | 0.153 | 6.692 |
| Numba (parallel) | — | 1,597.657 | — | 2.801 |
| SciPy (cKDTree) | — | 2,686.386 | — | 3.075 |
| scikit-learn (brute) | — | 10,209.350 | — | 10.366 |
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
| Parakeet (NumPy style) · untiled | 7.084 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.134 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.878 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.150 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.170 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.191 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.180 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.201 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.313 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.415 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.336 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.427 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.135 | 1,913.627 | 1.813 | 2.469 |
| Parakeet (par.nn helpers) | 68.180 | 1,958.690 | 0.320 | 2.304 |
| Parakeet (comprehension) | 67.916 | 1,478.640 | 0.961 | 1.809 |
| Parakeet (par.* combinators) | 68.140 | 2,338.071 | 0.320 | 2.934 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.645 | — | 0.088 | — |
| torch.compile | 34.355 | — | 3.426 | — |
| torch.compile (broadcast) | 90.915 | — | 2.767 | — |
| JAX jit | 148.528 | — | 7.830 | — |
| JAX jit (blocked GEMM) | 49.153 | 5,936.886 | 1.481 | 7.544 |
| PyKeOps | 46.499 | 2,353.839 | 0.132 | 7.889 |
| Numba (parallel) | — | 2,367.256 | — | 4.396 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.763 | 3,138.851 | 2.199 | 3.490 |
| Parakeet (par.nn helpers) | 27.726 | 3,049.109 | 0.330 | 3.422 |
| Parakeet (par.* combinators) | 46.443 | 5,969.562 | 2.783 | 6.987 |
| CuPy | 123.028 | — | 4.295 | — |
| PyTorch SDPA | 12.460 | 261.776 | 0.054 | 0.247 |
| torch.compile | 12.505 | — | 0.100 | — |
| JAX jit | 22.337 | — | 3.577 | — |
| JAX jit (causal SDPA) | 22.384 | 2,364.649 | 0.498 | 2.360 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 16.743 | 22.248 | 0.396 | 1.619 |
| Parakeet (comprehension) | 13.414 | 21.269 | 0.351 | 0.347 |
| Parakeet (NumPy broadcast) | 13.419 | 22.265 | 0.259 | 0.362 |
| Parakeet (for loop) | 13.413 | 18.720 | 0.296 | 0.367 |
| CuPy | 26.333 | — | 0.766 | — |
| PyTorch (scatter_add) | 26.311 | 90.131 | 0.067 | 0.086 |
| torch.compile | 13.197 | — | 0.808 | — |
| JAX jit | 14.527 | — | 0.153 | — |
| JAX jit (segment sum) | 25.355 | 91.935 | 0.141 | 0.192 |
| Numba (parallel) | — | 23.296 | — | 7.683 |
| Numba (serial) | — | 44.349 | — | 0.875 |
| NumPy | — | 158.898 | — | 0.166 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 92.794 | — | 1.427 | — |
| Parakeet (BFS->DFS, CUDA) | 93.291 | — | 1.208 | — |
| XGBoost (CUDA hist, 1 tree) | 5.930 | — | 0.073 | — |
| Parakeet (pure BFS, 1T) | — | 24.252 | — | 0.870 |
| Parakeet (pure BFS, multicore) | — | 14.395 | — | 0.942 |
| Parakeet (BFS->DFS, 1T) | — | 26.485 | — | 1.075 |
| Parakeet (BFS->DFS, multicore) | — | 12.295 | — | 1.133 |
| scikit-learn (HistGB) | — | 69.325 | — | 0.112 |
| LightGBM (1 tree) | — | 4.474 | — | 0.036 |
| XGBoost (hist, 1 tree) | — | 3.280 | — | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 53.492 | — | 0.054 | — |
| Parakeet (BFS->DFS, CUDA) | 52.767 | — | 0.053 | — |
| XGBoost (CUDA hist, 1 tree) | 4.612 | — | 0.005 | — |
| Parakeet (pure BFS, 1T) | — | 9.884 | — | 0.011 |
| Parakeet (pure BFS, multicore) | — | 6.126 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | — | 10.312 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | — | 5.910 | — | 0.006 |
| scikit-learn (HistGB) | — | 56.054 | — | 0.068 |
| LightGBM (1 tree) | — | 6.702 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.885 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.572 | 9,345.527 | 1.290 | 10.953 |
| Parakeet (par.nn helpers) | 37.587 | 8,670.280 | 0.232 | 9.697 |
| Parakeet (par.* combinators) | 86.499 | 191,033.409 | 1.320 | 182.892 |
| CuPy | 74.902 | — | 0.537 | — |
| PyTorch (cross_entropy) | 21.472 | 1,045.652 | 0.022 | 1.122 |
| torch.compile | 11.637 | — | 1.532 | — |
| JAX jit | 15.457 | — | 4.919 | — |
| JAX jit (blocked logsumexp) | 21.372 | 2,496.012 | 1.190 | 2.649 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.008 | 1.891 | 0.033 / 0.233 | 96 → 87 | 6.85e-05 |
| Medium | 3.650 | 5.698 | 0.009 / 1.067 | 178 → 149 | 6.66e-05 |
| Large | 14.468 | 17.484 | 0.103 / 0.888 | 307 → 193 | 5.64e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.412 | 30.029 | 0.648 | 0.140 | 0 | 0 | — |
| Parakeet functional FP32 | 4.377 | 38.127 | 14.550 | 9.241 | 7.6e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.785 | — | 19.285 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 7.354 | — | 7.854 | — | 7.2e-05 | — | 124 |
| Parakeet resident TF32 | 1.053 | — | 13.624 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 1.008 | — | 9.824 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 5.027 | — | 18.694 | — | 7.7e-05 | — | 106 |
| torch.compile FP32 | 3.580 | 24.452 | 15.907 | 23.921 | 4.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.618 | — | 6.001 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 3.819 | — | 9.448 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.997 | 31.454 | 38.870 | 1.509 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.584 | — | 13.330 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.237 | 30.460 | 10.161 | 0.730 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.891 | — | 5.355 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 42.205 | — | 9.794 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.945 | 160.079 | 0.084 | 0.548 | 0 | 0 | — |
| Parakeet functional FP32 | 23.854 | 257.502 | 24.878 | 22.430 | 2.6e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 8.274 | — | 20.664 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.820 | — | 13.784 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 4.849 | — | 36.623 | — | 7.6e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 3.650 | — | 23.657 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.798 | — | 26.481 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 8.417 | 120.353 | 12.053 | 11.279 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.265 | — | 9.568 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 6.310 | — | 9.971 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.349 | 234.183 | 53.041 | 1.228 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.152 | — | 17.504 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.240 | 242.865 | 16.134 | 1.090 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.698 | — | 7.297 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 292.697 | — | 24.392 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.166 | 762.996 | 0.066 | 1.670 | 0 | 0 | — |
| Parakeet functional FP32 | 102.593 | 1,238.248 | 55.111 | 44.708 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 24.378 | — | 47.743 | — | 8.1e-05 (3 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 152.211 | — | 24.310 | — | 8.1e-05 (4 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.912 | — | 71.079 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 14.468 | — | 43.865 | — | 8.1e-05 (6 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 28.528 | — | 61.330 | — | 8.1e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.967 | 515.107 | 17.890 | 14.863 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 15.045 | — | 14.212 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.071 | — | 11.365 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.978 | 991.051 | 51.615 | 2.235 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.296 | — | 19.061 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 45.311 | 981.495 | 17.242 | 2.152 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.484 | — | 8.794 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,317.525 | — | 50.214 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.31.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.814 | 0.641 |
| Parakeet TF32 PTX | 9.556 | 31.130 |
| Parakeet TF32 NVRTC | 7.525 | 29.423 |
| Parakeet TF32 nvcc | 7.606 | 29.944 |
| torch.compile FP32 | 8.549 | 13.771 |
| torch.compile TF32 | 5.139 | 8.195 |
| torch.compile SDPA TF32 | 5.211 | 8.400 |
| JAX jit FP32 | 12.259 | 49.458 |
| JAX jit TF32 | 7.049 | 17.008 |
| JAX tuned (QKV + SDPA) FP32 | 10.088 | 15.547 |
| JAX tuned (QKV + SDPA) TF32 | 5.550 | 6.650 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.735 | 1,299.966 | 0.406 | 3.267 |
| Parakeet (2D comprehension) | 25.140 | 1,044.678 | 0.294 | 1.298 |
| PyTorch (CUDA eager) | 301.794 | — | 0.389 | — |
| PyTorch (CUDA torch.compile) | 16.213 | — | 73.815 | — |
| JAX (CUDA jit) | 22.612 | — | 4.436 | — |
| Numba (parallel) | — | 1,060.994 | — | 1.945 |
| PyTorch (shifted stencil) | — | 15,842.668 | — | 15.578 |
| JAX (jit shifted stencil) | — | 2,214.210 | — | 3.002 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 49.883 | 805.445 | 1.589 | 1.318 |
| Parakeet (online parfor, O(N) mem) | 1,169.336 | 1,214.819 | 1.446 | 1.474 |
| PyTorch (CUDA eager) | 46.501 | — | 0.252 | — |
| PyTorch (CUDA torch.compile) | 15.981 | — | 18.464 | — |
| JAX (CUDA jit) | 12.407 | — | 4.142 | — |
| SciPy (cdist + logsumexp) | — | 24,229.157 | — | 24.130 |
| Numba (parallel online) | — | 1,258.453 | — | 3.248 |
| PyTorch (cdist + logsumexp) | — | 2,827.835 | — | 2.791 |
| JAX (jit + logsumexp) | — | 1,880.951 | — | 1.901 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.744 | 664.258 | 0.235 | 0.894 |
| Parakeet (NumPy vectorized) | 9.625 | 671.633 | 0.425 | 1.118 |
| PyTorch (CUDA eager) | 873.830 | — | 0.875 | — |
| JAX (CUDA jit) | 34.418 | — | 0.156 | — |
| NumPy (vectorized RK4) | — | 33,931.198 | — | 35.370 |
| Numba (parallel) | — | 630.355 | — | 1.230 |
| PyTorch (vectorized RK4) | — | 9,129.851 | — | 3.717 |
| JAX (jit + fori_loop) | — | 5,086.659 | — | 5.167 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,007.256 | 941.726 | 1.227 | 1.501 |
| Parakeet (par.value_and_grad) | 75.837 | 3,387.552 | 0.707 | 3.833 |
| Parakeet (closed-form grad) | 74.767 | 3,302.850 | 0.712 | 3.908 |
| PyTorch (CUDA autograd) | 35.174 | — | 0.090 | — |
| JAX (CUDA jit + value_and_grad) | 31.181 | — | 0.352 | — |
| NumPy (vectorized GD) | — | 2,935.225 | — | 3.662 |
| Numba (parallel) | — | 889.018 | — | 2.293 |
| PyTorch (autograd GD) | — | 4,780.385 | — | 4.284 |
| JAX (jit + value_and_grad) | — | 4,407.222 | — | 4.926 |
| scikit-learn (L-BFGS solver) | — | 725.998 | — | 0.766 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.241 | 20.960 | 0.291 | 0.662 |
| JAX (sorted segment sum) | 6.601 | — | 0.144 | — |
| Parakeet (comprehension) | — | 21.061 | — | 0.335 |
| Parakeet (loop, 1T) | — | 21.887 | — | 0.331 |
| SciPy (scipy.sparse CSR) | — | 57.794 | — | 0.059 |
| Numba (parallel) | — | 38.090 | — | 1.334 |
| PyTorch (sparse CSR mm) | — | 23.424 | — | 0.068 |
| JAX (jit segment_sum) | — | 160.925 | — | 0.413 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.451 | 1.953 | 0.297 | 0.275 |
| JAX (batched anti-diagonals) | 3.759 | — | 0.123 | — |
| Parakeet (loop, 1T) | — | 30.003 | — | 0.269 |
| Numba (parallel) | — | 2.083 | — | 1.357 |
| NumPy (anti-diagonal batched) | — | 1,094.976 | — | 1.145 |
| PyTorch (anti-diagonal batched) | — | 166.439 | — | 0.159 |
| JAX (vmap + lax.scan) | — | 62.312 | — | 0.423 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.500 | 3.363 | 0.343 | 0.316 |
| JAX (jit + lax.scan) | 3.692 | 33.779 | 0.121 | 0.285 |
| NumPy (batched vectorized) | — | 399.562 | — | 0.406 |
| Numba (parallel) | — | 3.413 | — | 1.931 |
| PyTorch (batched vectorized) | — | 72.548 | — | 0.063 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.254 | 16.387 | 0.301 | 1.850 |
| Parakeet (par.map) | 0.258 | — | 0.237 | — |
| Parakeet (comprehension) | 0.247 | 13.376 | 0.231 | 0.214 |
| PyTorch (torch.compile) | 0.127 | — | 2.460 | — |
| PyTorch (eager) | 0.659 | — | 0.060 | — |
| JAX (jit) | 0.303 | — | 0.147 | — |
| Parakeet (par operators) | — | 12.643 | — | 0.220 |
| Parakeet (loop, 1T) | — | 15.793 | — | 0.217 |
| NumPy (broadcast) | — | 159.742 | — | 0.178 |
| Numba (parallel) | — | 4.003 | — | 1.134 |
| Numba (1T) | — | 86.907 | — | 0.346 |
| PyTorch (CPU) | — | 43.983 | — | 0.140 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.196 | — | 0.228 | — |
| Parakeet (comprehension) | 0.204 | 3.712 | 0.250 | 0.205 |
| JAX (jit) | 4.305 | — | 0.105 | — |
| Parakeet (par operators) | — | 3.764 | — | 0.243 |
| Parakeet (loop, 1T) | — | 89.684 | — | 0.284 |
| NumPy (vectorized) | — | 1,268.786 | — | 1.258 |
| Numba (parallel) | — | 7.486 | — | 0.684 |
| Numba (1T) | — | 88.536 | — | 0.350 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.095 | — | 0.231 | — |
| Parakeet (NumPy) | 2.351 | 20.194 | 1.607 | 0.569 |
| Parakeet (comprehension) | 9.107 | 3.759 | 1.629 | 0.285 |
| PyTorch (torch.compile) | 0.396 | — | 0.987 | — |
| JAX (jit) | 0.414 | — | 1.609 | — |
| Parakeet (par operators) | — | 2.891 | — | 0.258 |
| Parakeet (loop, 1T) | — | 58.638 | — | 0.292 |
| NumPy (broadcast) | — | 1,018.095 | — | 1.006 |
| Numba (parallel) | — | 3.965 | — | 0.563 |
| PyTorch (broadcast) | — | 103.189 | — | 0.091 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.972 | 15.321 | 0.464 | 0.418 |
| Parakeet (par.parfor) | 26.030 | — | 0.282 | — |
| Parakeet (comprehension) | 0.728 | 14.902 | 0.298 | 0.360 |
| PyTorch (torch.compile) | 0.281 | — | 2.808 | — |
| JAX (jit) | 2.079 | — | 0.062 | — |
| Parakeet (par operators) | — | 7.856 | — | 0.320 |
| Parakeet (loop, 1T) | — | 58.492 | — | 0.332 |
| NumPy (slicing) | — | 32.918 | — | 0.029 |
| Numba (parallel) | — | 7.710 | — | 0.536 |
| PyTorch (conv2d) | — | 50.956 | — | 0.087 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.521 | — | 0.236 | — |
| JAX (associative_scan) | 0.828 | — | 1.308 | — |
| Parakeet (parallel scan) | — | 12.992 | — | 0.236 |
| Parakeet (SciPy lfilter) | — | 2.295 | — | 0.240 |
| Parakeet (1T) | — | 29.751 | — | 0.204 |
| SciPy (lfilter) | — | 59.275 | — | 0.060 |
| Numba (1T) | — | 20.053 | — | 0.160 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.062 | 12.634 | 0.682 | 0.532 |
| Parakeet (comprehension) | 4.054 | 13.294 | 0.589 | 0.511 |
| PyTorch (torch.compile) | 0.393 | — | 1.460 | — |
| JAX (jit) | 0.990 | — | 0.377 | — |
| Parakeet (loop, 1T) | — | 305.669 | — | 0.731 |
| NumPy (matmul + add.at) | — | 126.023 | — | 0.127 |
| Numba (parallel) | — | 13.559 | — | 3.257 |
| PyTorch (cdist + scatter) | — | 19.028 | — | 0.046 |
| scikit-learn (KMeans, 1 iter) | — | 58.900 | — | 0.112 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.31.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 7.992 | — | 0.405 | — |
| Parakeet (Biotite sequences to score) | 26.452 | 5.123 | 0.520 | 0.681 |
| Parakeet (score-only, multicore) | — | 1.368 | — | 0.406 |
| Parakeet (traceback, multicore) | — | 1.582 | — | 0.702 |
| Parakeet (traceback, 1T) | — | 16.343 | — | 0.602 |
| Biopython (C PairwiseAligner) | — | 17.354 | — | 0.021 |
| Biotite (Cython align_optimal) | — | 26.194 | — | 0.027 |
| parasail (C SIMD) | — | 14.667 | — | 0.015 |
| Numba (parallel) | — | 1.479 | — | 1.482 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.209 | — | 0.504 | — |
| Parakeet (list[str] to result) | 45.506 | 2.169 | 0.480 | 0.305 |
| Parakeet (pandas Arrow strings to result) | 45.085 | 1.478 | 0.333 | 0.295 |
| Parakeet (Myers, multicore) | — | 0.904 | — | 0.659 |
| Parakeet (Myers, 1T) | — | 4.515 | — | 0.229 |
| Parakeet (naive DP, multicore) | — | 4.252 | — | 0.287 |
| edlib (C++ Myers) | — | 7.356 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.980 | — | 0.005 |
| Numba (parallel) | — | 0.844 | — | 2.607 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.684 | — | 1.327 | — |
| PyTorch (torch.compile float32) | 0.746 | — | 2.134 | — |
| Parakeet (tiled, multicore) | — | 38.539 | — | 3.830 |
| Parakeet (tiled, 1T) | — | 60.994 | — | 0.494 |
| Parakeet (naive loop, 1T) | — | 76.804 | — | 0.284 |
| RDKit (C++ BulkTanimoto) | — | 322.481 | — | 0.336 |
| Numba (parallel) | — | 3.689 | — | 0.999 |
| SciPy (cdist jaccard) | — | 8,520.088 | — | 8.485 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.005 | — | 3.582 | — |
| Parakeet (comprehension) | 1.103 | — | 3.651 | — |
| Parakeet (Biotite atoms to result) | 1.975 | — | 3.793 | — |
| PyTorch (batched SVD) | 1.568 | 8.168 | 0.665 | 0.053 |
| Parakeet (par.map, multicore) | — | 1.427 | — | 3.679 |
| Parakeet (comprehension, multicore) | — | 1.523 | — | 3.347 |
| Parakeet (naive loop, 1T) | — | 15.716 | — | 2.231 |
| NumPy (batched SVD) | — | 26.773 | — | 0.031 |
| Biotite (batched f32) | — | 26.432 | — | 0.032 |
| Parakeet (Biotite structures to result) | — | 2.813 | — | 3.182 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.433 | — | 0.259 | — |
| PyTorch (scatter_add) | 0.819 | — | 0.026 | — |
| Parakeet (scatter, multicore) | — | 24.713 | — | 0.351 |
| Parakeet (scatter, 1T) | — | 22.849 | — | 0.239 |
| Parakeet (naive loop, 1T) | — | 19.931 | — | 0.250 |
| NumPy (6× bincount) | — | 34.440 | — | 0.042 |
| Numba (1T) | — | 7.893 | — | 0.287 |
| Numba (parallel) | — | 88.964 | — | 3.315 |
| PyTorch (scatter) | — | 19.018 | — | 0.031 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.214 | 1.284 | 0.550 | 0.401 |
| Parakeet (par.parfor) | 0.206 | 1.617 | 0.340 | 0.345 |
| Parakeet (NumPy) | 0.464 | 6.102 | 1.848 | 1.859 |
| Parakeet (Biotite atoms to result) | 1.691 | — | 5.432 | — |
| PyTorch (torch.compile) | 0.078 | — | 1.328 | — |
| JAX (jit) | 0.225 | — | 0.321 | — |
| Parakeet (loop, 1T) | — | 10.570 | — | 0.308 |
| NumPy (broadcast) | — | 33.372 | — | 0.035 |
| Biotite (dihedral) | — | 47.167 | — | 0.044 |
| Numba (parallel) | — | 1.529 | — | 1.245 |
| PyTorch (vectorized) | — | 13.995 | — | 0.021 |
| Parakeet (Biotite backbone to result) | — | 9.096 | — | 4.785 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.664 | — | 0.393 | — |
| Parakeet (filter_pairs) | 1.976 | — | 0.322 | — |
| Parakeet (Biotite atoms to result) | 4.087 | 3.756 | 0.392 | 0.351 |
| PyTorch (cdist + nonzero) | 0.834 | — | 0.033 | — |
| Parakeet (cell list, multicore) | — | 1.519 | — | 0.866 |
| Parakeet (filtered comprehension) | — | 2.030 | — | 0.305 |
| Parakeet (par.filter_pairs) | — | 2.795 | — | 0.286 |
| Parakeet (loop, 1T) | — | 15.276 | — | 0.285 |
| SciPy (cKDTree.query_pairs) | — | 5.743 | — | 0.008 |
| Biotite (CellList) | — | 7.789 | — | 0.013 |
| Numba (parallel O(N^2)) | — | 4.373 | — | 1.619 |
| SciPy (cdist full matrix) | — | 109.796 | — | 0.118 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 129.869 | 175.175 | 0.632 | 0.599 |
| Parakeet (FASTQ text pairs to result) | 175.906 | 193.138 | 0.665 | 0.632 |
| Parakeet (read comprehension) | — | 165.151 | — | 0.700 |
| Parakeet (rolling loop, 1T) | — | 267.844 | — | 0.679 |
| Numba (parallel rolling) | — | 537.193 | — | 4.112 |
| Biotite (KmerAlphabet) | — | 7,364.913 | — | 12.534 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.013 | — | 0.734 | — |
| Parakeet (list[str] to result) | 7.624 | 4.751 | 0.238 | 0.232 |
| Parakeet (packed, multicore) | — | 1.706 | — | 0.970 |
| Parakeet (packed, 1T) | — | 9.795 | — | 0.564 |
| Numba (same unitig scoring, parallel) | — | 1.725 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 6.299 | — | 0.754 | — |
| Parakeet (list[str] to abundance) | 34.304 | 62.375 | 0.798 | 0.953 |
| Parakeet (rolling EC + EM, multicore) | — | 10.114 | — | 0.839 |
| Parakeet (k-mer + EM, multicore) | — | 142.853 | — | 0.774 |
| Parakeet (rolling EC + EM, 1T) | — | 86.293 | — | 0.756 |
| salmon quant (C++ CLI, multithreaded) | — | 1,012.048 | — | 1.038 |
| Numba (parallel EC + EM) | — | 75.123 | — | 5.287 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 19.100 | 5.201 | 1.949 | 1.367 |
| Parakeet (par.parfor, 32T) | — | 4.549 | — | 1.937 |
| Parakeet (1T) | — | 30.246 | — | 0.036 |
| Numba (parallel, 32T) | — | 14.231 | — | 13.843 |
| isovar (openvax Python) | — | 16,086.022 | — | 16.780 |
| Python (pure reference) | — | 2,600.079 | — | 2.628 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/pandas_suite.py#L289)

The default-range workload subtracts a 96,000-row Series from a 64,000-row Series. The reference checks all 32,000 unmatched rows. An earlier candidate also produced a nullable result when two columns came from the same filtered frame. Both hardware runs rejected that candidate. The compiler now recognizes their shared index levels and keeps the dense arithmetic result.

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 3.068 | 1.804 | 0.901 | 0.624 |
| Parakeet (pandas, dense keys) | 3.755 | 3.702 | 0.804 | 1.053 |
| Parakeet (SeriesGroupBy .agg) | 3.699 | 3.877 | 0.586 | 0.703 |
| Parakeet (pandas, dynamic keys) | 20.917 | 31.869 | 1.237 | 0.877 |
| Parakeet (direct pd.DataFrame) | 26.006 | 58.722 | 0.970 | 0.873 |
| pandas (eager) | — | 23.239 | — | 0.029 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 59.396 | 48.543 | 1.231 | 0.796 |
| Parakeet (direct pd.DataFrame) | 67.153 | 60.471 | 1.007 | 0.701 |
| pandas (eager) | — | 21.400 | — | 0.030 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.770 | 15.021 | 1.080 | 1.094 |
| Parakeet (direct pd.DataFrame) | 21.393 | 20.186 | 1.004 | 0.726 |
| pandas (eager) | — | 10.121 | — | 0.015 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.610 | 3.008 | 0.453 | 0.449 |
| Parakeet (direct pd.DataFrame) | 7.421 | 7.314 | 0.317 | 0.310 |
| pandas (eager) | — | 4.959 | — | 0.010 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.349 | 2.559 | 0.480 | 0.593 |
| Parakeet (direct pd.Series) | 13.834 | 5.032 | 0.362 | 0.341 |
| pandas (eager) | — | 21.837 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 21.039 | 25.382 | 0.830 | 0.758 |
| Parakeet (direct pd.Series) | 23.727 | 27.769 | 0.640 | 0.424 |
| pandas (eager) | — | 26.486 | — | 0.047 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.909 | 1.946 | 0.473 | 0.479 |
| Parakeet (direct pd.Series Arrow) | 3.250 | 2.420 | 0.314 | 0.317 |
| pandas (eager, object str) | — | 18.690 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 19.676 | — | 0.024 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.405 | 10.562 | 0.624 | 0.711 |
| Parakeet (direct pd.Series Float64) | 15.354 | 12.904 | 0.467 | 0.423 |
| pandas (eager) | — | 31.088 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.255 | 4.678 | 0.428 | 0.416 |
| Parakeet (direct pd.DataFrame) | 7.438 | 8.880 | 0.334 | 0.387 |
| pandas (eager) | — | 25.195 | — | 0.039 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.983 | 0.593 | 0.303 | 0.238 |
| Python class + NumPy (eager) | — | 1.454 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.767 | 2.399 | 0.282 | 0.192 |
| Parakeet (Alphabet LUT) | 3.330 | 0.894 | 0.266 | 0.194 |
| Parakeet (loop) | 1.743 | — | 0.280 | — |
| Parakeet (loop, 1T) | — | 0.616 | — | 0.225 |
| NumPy (broadcast) | — | 15.172 | — | 0.017 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.213 | 2.518 | 1.802 | 1.184 |
| pandas (eager) | — | 0.462 | — | 0.001 |

### Outer alignment of default ranges (64k and 96k rows)

![Outer alignment of default ranges (64k and 96k rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.692 | 2.437 | 0.388 | 0.279 |
| pandas (eager) | — | 1.107 | — | 0.002 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 6.556 | 5.840 | 0.395 | 0.344 |
| pandas (eager) | — | 4.867 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.960 | 2.110 | 0.450 | 0.457 |
| pandas (eager) | — | 5.736 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.653 | 0.723 |
| Parakeet (comprehension) | 0.685 | 0.458 |
| Parakeet (par.* combinators) | 0.684 | 0.474 |
| Parakeet (par.map) | 0.718 | 0.455 |
| Parakeet (for loop) | 0.617 | 0.469 |
| Numba (parallel) | 0.409 | 1.420 |
| Faiss (IndexFlatL2) | 0.078 | 0.004 |
| SciPy (cKDTree) | 11.673 | 0.012 |
| scikit-learn (brute) | 1.275 | 0.025 |
| PyKeOps | 0.092 | 6.080 |
| PyTorch (cdist) | 0.434 | 0.020 |
| NumPy | 17.014 | 0.021 |
| JAX jit (blocked GEMM) | 0.681 | 0.262 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.456 | 0.543 |
| Parakeet (par.nn helpers) | 1.389 | 0.369 |
| Parakeet (comprehension) | 0.989 | 0.332 |
| Parakeet (par.* combinators) | 1.428 | 0.368 |
| Parakeet (for loop) | 4.164 | 0.364 |
| Numba (parallel) | 0.788 | 2.126 |
| PyKeOps | 0.205 | 5.652 |
| SciPy (cdist) | 1.642 | 0.010 |
| PyTorch (cdist) | 0.878 | 0.005 |
| NumPy | 18.780 | 0.018 |
| JAX jit (blocked GEMM) | 2.931 | 0.121 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.786 | 0.002 |
| Parakeet (comprehension) | 1.755 | 0.002 |
| Parakeet (par.* combinators) | 1.803 | 0.002 |
| Parakeet (par.map) | 1.626 | 0.002 |
| Parakeet (for loop) | 1.648 | 0.002 |
| Numba (parallel) | 4.647 | 0.004 |
| Faiss (IndexFlatL2) | 1.043 | 0.004 |
| SciPy (cKDTree) | 15.509 | 0.021 |
| scikit-learn (brute) | 19.255 | 0.020 |
| PyKeOps | 2.475 | 0.006 |
| PyTorch (cdist) | 1.851 | 0.022 |
| NumPy | 356.000 | 0.349 |
| JAX jit (blocked GEMM) | 7.093 | 0.119 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.873 | 0.006 |
| Parakeet (par.nn helpers) | 4.812 | 0.005 |
| Parakeet (comprehension) | 3.796 | 0.004 |
| Parakeet (par.* combinators) | 5.098 | 0.005 |
| Parakeet (for loop) | 23.841 | 0.023 |
| Numba (parallel) | 6.964 | 0.010 |
| PyKeOps | 4.606 | 0.007 |
| SciPy (cdist) | 100.143 | 0.098 |
| PyTorch (cdist) | 11.677 | 0.098 |
| NumPy | 372.040 | 0.390 |
| JAX jit (blocked GEMM) | 14.265 | 0.148 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.357 | 0.350 |
| Parakeet (par.nn helpers) | 2.437 | 0.353 |
| Parakeet (par.* combinators) | 12.296 | 1.100 |
| PyTorch SDPA | 0.480 | 0.003 |
| NumPy | 7.178 | 0.018 |
| JAX jit (causal SDPA) | 4.446 | 0.191 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.308 | 0.364 |
| Parakeet (par.nn helpers) | 2.622 | 0.337 |
| Parakeet (par.* combinators) | 16.930 | 0.302 |
| PyTorch (cross_entropy) | 0.527 | 0.006 |
| NumPy | 4.644 | 0.018 |
| JAX jit (blocked logsumexp) | 4.525 | 0.214 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.863 | 0.331 |
| Parakeet (comprehension) | 0.945 | 0.330 |
| Parakeet (NumPy broadcast) | 0.840 | 0.325 |
| Parakeet (for loop) | 0.847 | 0.343 |
| Numba (parallel) | 0.933 | 3.658 |
| Numba (serial) | 0.317 | 0.512 |
| PyTorch (scatter_add) | 0.658 | 0.003 |
| NumPy | 0.923 | 0.001 |
| JAX jit (segment sum) | 1.081 | 0.123 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.31.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`4cd4bfa6bed6`](https://github.com/iskandr/parakeet/commit/4cd4bfa6bed672c3b3a114ea9c2bddb7477b90d2).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-06eCxwOr0yqGJlLAuTlhZF) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-33kFu9hdqf6tnEvSPCnxBd) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-1PDVpIGZdGoC1F69hY6j2f) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-U0RmDh67Sh5ooApKMNPADu) · [local_containers](https://modal.com/apps/iskandr/main/ap-H9DySq1fDFua4SKnO2R7yc) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-o0UzF3yG8iJedang9KAJER) · [index_networks](https://modal.com/apps/iskandr/main/ap-28ydDuBTWb6Y0yIeSLIHHG) · [isovar](https://modal.com/apps/iskandr/main/ap-gmLVnWUWFgsryEkDPJ2QpR) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-LlP6EkpwofjdPuyntcWmwL) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-mdbY85R5WK2Uv2N1w0N3H8) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-OVC1nqTq3tiftvRszoKsQ0) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-O0vCcXa43Tljti9Ic06muf) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-bosjipTPgn08cQtBD3omR5) · [pandas](https://modal.com/apps/iskandr/main/ap-fZ5t05fiyhsAtrbNs1PJvL) · [torch_interop](https://modal.com/apps/iskandr/main/ap-6mqKBqN0SD2N81gll24neN) · [nanogpt](https://modal.com/apps/iskandr/main/ap-8SQ44FdRP8JXuk6xbfnN2p) · [trees](https://modal.com/apps/iskandr/main/ap-a3BkAeSg3R04dxVCh97R3a) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-CymPgR7JEOdUdEsCOwPdWd)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-dzQYiYD5Y1wxYwUQyfD6qB) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-ajWbqrY1Q5QfigBIMnDXiN) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-HhXuDc8ZbfQy64bAkFwR0f) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-ijLU7r2MrTPbOnLjLiUyI7) · [local_containers](https://modal.com/apps/iskandr/main/ap-kWPxlhSNXseeML3y0q5fXu) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-f5ll92kCvLmi9rPNpNsdDZ) · [index_networks](https://modal.com/apps/iskandr/main/ap-x923y9P1st4NkY3kTjnUkP) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-IRoCMMZnokfV0pRVnUTOsY) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-NsiwSpGxby9Jy3dQsocGCC) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-ogzEvSDyzEVyr1iAO6livx) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-qwYchHY4i14bcqFam5PrkR) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-7eSiBnc4ruLP4XvYwVV8OL) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-S2KDUEHAA17MrlzuzD9fbH) · [torch_interop](https://modal.com/apps/iskandr/main/ap-FUHjVMnLeHAHpSaoad9hCb) · [nanogpt](https://modal.com/apps/iskandr/main/ap-eZrBDHd6B1ai1tVTDIHOfr) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-npyKRgUbBFOni2MsyL3RO0)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.31.1/benchmarks)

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

The projected-moments workload compares direct PTX and NVRTC on the same column-reduction schedule. It checks both outputs against float64 references, records synchronized first calls and warmed samples, and verifies the selected compiler for each kernel. An earlier candidate reused a PTX specialization for the NVRTC call. Its timings were discarded. The CPU tensor stage of that candidate also reported an eager PyTorch projection mismatch in 11 of 1,024 rows. [CPU projection investigation](https://github.com/iskandr/parakeet/issues/194)

The typed recurrent projection runs one shape-checked graph through native Parakeet and through StableHLO on JAX PJRT. Its six iterations use float32 operands. The first A100 candidate accepted the default backend contraction precision, and 14,498 of 16,384 results exceeded the reference tolerance. The published run requests the highest operand precision, verifies the exported loop and contraction, and checks both implementations against the same float64 recurrence.

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 1,024)

![Four matrix factors and one vector (width 1,024)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.192 | 0.725 | 0.675 | 0.569 |
| Parakeet (source order) | 213.494 | 18.986 | 1.054 | 0.227 |
| JAX jit (factored) | 0.176 | 0.635 | 0.184 | 0.291 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.177 | 0.608 | 0.457 | 0.203 |
| Parakeet (source order) | 0.715 | 0.343 | 0.360 | 0.187 |
| JAX jit (factored) | 0.187 | 0.165 | 0.149 | 0.084 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.132 | 0.548 | 0.458 | 0.224 |
| Parakeet (source order) | 0.974 | 1.106 | 0.418 | 0.213 |
| JAX jit (factored) | 0.290 | 0.356 | 0.092 | 0.072 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.301 | 1.294 | 0.580 | 0.194 |
| Parakeet (separate projections) | 0.343 | 1.160 | 0.559 | 0.009 |
| JAX jit (factored) | 0.334 | 2.981 | 2.962 | 0.069 |

### Typed recurrent projection (6 steps, 256 × 64)

![Typed recurrent projection (6 steps, 256 × 64)](assets/release/index_networks-typed_recurrence.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native) | 0.217 | 2.652 | 0.493 | 0.277 |
| StableHLO (JAX PJRT) | 0.281 | 0.728 | 0.865 | 0.067 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.162 | — | 0.188 | — |
| Parakeet (NVRTC) | 0.139 | — | 0.073 | — |
| JAX jit | 0.164 | 0.887 | 0.074 | 0.021 |
| Parakeet (CPU) | — | 0.312 | — | 0.256 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.501 | 2.619 | 0.970 | 0.673 |
| JAX jit (sorted segment reductions) | 0.714 | 7.154 | 0.481 | 0.525 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.010 | 2.213 | 0.398 | 0.216 |
| JAX jit (rolling hyperplane JVP) | 3.278 | 7.540 | 0.145 | 0.306 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.780 | 1.408 | 0.515 | 0.497 |
| JAX jit (rolling hyperplanes) | 3.462 | 3.923 | 0.233 | 0.357 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.838 | 1.661 | 0.345 | 0.542 |
| Parakeet (Arrow input) | 4.729 | 6.153 | 0.244 | 0.230 |
| pandas Categorical | — | 0.048 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.177 | 1.344 | 0.197 | 0.190 |
| JAX jit (static dictionary) | 0.176 | 0.347 | 0.080 | 0.100 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.219 | 0.863 | 0.280 | 0.383 |
| JAX jit (packed gather) | 0.186 | 0.512 | 0.097 | 0.107 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.711 | 14.236 | 0.007 | 0.574 |
| PyTorch eager | 0.436 | 3.280 | 0.001 | 0.002 |
| torch.compile | 0.421 | 0.721 | 1.802 | 3.147 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 13.226 | 296.711 | 21.668 | 21.811 |
| PyTorch eager | 5.744 | 41.564 | 0.007 | 0.182 |
| torch.compile | 2.173 | 19.753 | 9.630 | 7.621 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.848 | 1.482 | 2.693 | 0.549 |
| PyTorch eager | 0.077 | 3.285 | 0.196 | 0.051 |
| torch.compile | 0.118 | 1.663 | 6.093 | 20.275 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.470 | 2.680 | 1.852 | 0.785 |
| xarray with CuPy | 0.398 | — | 0.312 | — |
| xarray with NumPy | — | 3.642 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.910 | 2.477 | 0.551 | 1.141 |
| xarray with CuPy | 0.644 | — | 0.108 | — |
| xarray with NumPy | — | 9.451 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.359 | 2.788 | 0.469 | 0.379 |
| CuPy sparse | 0.569 | — | 8.975 | — |
| SciPy sparse | — | 7.629 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.567 | 2.244 | 0.469 | 0.401 |
| CuPy | 1.720 | — | 6.042 | — |
| Parakeet (Arrow batch to result) | 2.018 | 3.795 | 0.003 | 0.006 |
| NumPy | — | 0.563 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 7.583 | 17.240 | 2.437 | 0.876 |
| CuPy | 0.955 | — | 6.183 | — |
| NumPy | — | 3.893 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.995 | 1.090 | 1.492 | 0.979 |
| CuPy | 0.891 | — | 6.885 | — |
| NumPy | — | 8.571 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.521 | 1.591 | 1.033 | 0.649 |
| CuPy | 0.536 | — | 1.185 | — |
| NumPy | — | 0.736 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.339 | 0.809 | 1.563 | 0.458 |
| CuPy | 0.331 | — | 0.326 | — |
| NumPy | — | 0.504 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.527 | 2.229 | 0.918 | 0.725 |
| CuPy | 0.925 | — | 0.100 | — |
| NumPy | — | 1.382 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.330 | 0.782 | 0.337 | 0.276 |
| CuPy | 0.122 | — | 0.464 | — |
| NumPy | — | 0.509 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.360 | 0.168 | 0.243 | 0.190 |
| RDKit bulk (CPU) | 0.028 | 0.031 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 10.012 | 9.439 | 0.011 | 0.010 |
| RDKit parse and bulk (CPU) | 6.067 | 5.766 | 0.006 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.31.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.485 | 1.089 | 0.653 | 0.608 |
| JAX ragged_dot | 0.356 | 6.086 | 4.200 | 0.206 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.420 | 0.818 | 0.328 | 0.273 |
| CuPy | 0.611 | — | 7.234 | — |
| NumPy | — | 1.917 | — | 0.005 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.418 | 0.609 | 0.319 | 0.220 |
| CuPy | 0.339 | — | 0.257 | — |
| NumPy | — | 1.050 | — | 0.002 |

<!-- end measurements -->
