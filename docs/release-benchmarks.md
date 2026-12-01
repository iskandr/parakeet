# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.5 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.5) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.929 | 390.355 | 0.797 | 1.083 |
| Parakeet (comprehension) | 29.944 | 411.499 | 0.659 | 0.776 |
| Parakeet (par.* combinators) | 31.665 | 392.466 | 0.662 | 0.790 |
| Parakeet (par.map) | 29.982 | 409.213 | 0.280 | 0.781 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.443 | — | 0.271 | — |
| torch.compile | 19.749 | — | 7.341 | — |
| torch.compile (broadcast) | 81.016 | — | 7.150 | — |
| JAX jit | 130.374 | — | 0.370 | — |
| JAX jit (blocked GEMM) | 25.050 | 634.821 | 2.224 | 1.112 |
| Faiss (IndexFlatL2) | 17.919 | 1,041.389 | 0.111 | 1.134 |
| PyKeOps | 42.750 | 1,194.821 | 0.212 | 6.277 |
| Numba (parallel) | — | 1,549.178 | — | 2.726 |
| SciPy (cKDTree) | — | 6,695.949 | — | 7.359 |
| scikit-learn (brute) | — | 9,499.800 | — | 9.665 |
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
| Parakeet (NumPy style) · untiled | 6.450 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.192 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.468 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.202 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.240 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.252 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.254 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.264 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.333 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.483 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.362 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.486 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 69.000 | 2,389.969 | 2.044 | 2.843 |
| Parakeet (par.nn helpers) | 68.976 | 2,393.753 | 0.379 | 2.676 |
| Parakeet (comprehension) | 69.153 | 1,608.487 | 1.115 | 1.871 |
| Parakeet (par.* combinators) | 69.545 | 2,390.751 | 0.393 | 2.682 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 90.077 | — | 0.096 | — |
| torch.compile | 37.887 | — | 4.350 | — |
| torch.compile (broadcast) | 99.191 | — | 3.419 | — |
| JAX jit | 151.012 | — | 7.286 | — |
| JAX jit (blocked GEMM) | 50.815 | 4,207.809 | 1.719 | 5.510 |
| PyKeOps | 46.562 | 2,224.432 | 0.147 | 6.707 |
| Numba (parallel) | — | 2,254.303 | — | 3.801 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.949 | 3,313.261 | 2.517 | 3.592 |
| Parakeet (par.nn helpers) | 28.071 | 3,309.089 | 0.402 | 3.604 |
| Parakeet (par.* combinators) | 46.550 | 5,172.991 | 3.167 | 6.240 |
| CuPy | 128.862 | — | 5.987 | — |
| PyTorch SDPA | 14.305 | 153.759 | 0.086 | 0.181 |
| torch.compile | 14.470 | — | 0.143 | — |
| JAX jit | 24.052 | — | 3.778 | — |
| JAX jit (causal SDPA) | 24.108 | 1,796.715 | 0.577 | 1.893 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.512 | 11.220 | 0.478 | 0.259 |
| Parakeet (comprehension) | 13.509 | 13.608 | 0.435 | 0.267 |
| Parakeet (NumPy broadcast) | 13.500 | 13.252 | 0.321 | 0.267 |
| Parakeet (for loop) | 13.509 | 16.264 | 0.347 | 0.270 |
| CuPy | 26.359 | — | 1.002 | — |
| PyTorch (scatter_add) | 26.356 | 78.692 | 0.070 | 0.075 |
| torch.compile | 13.257 | — | 1.091 | — |
| JAX jit | 13.336 | — | 0.184 | — |
| JAX jit (segment sum) | 25.520 | 56.766 | 0.175 | 0.148 |
| Numba (parallel) | — | 14.194 | — | 1.936 |
| Numba (serial) | — | 43.070 | — | 0.618 |
| NumPy | — | 133.183 | — | 0.133 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 93.177 | — | 1.428 | — |
| Parakeet (BFS->DFS, CUDA) | 93.396 | — | 1.201 | — |
| XGBoost (CUDA hist, 1 tree) | 4.867 | — | 0.058 | — |
| Parakeet (pure BFS, 1T) | — | 23.221 | — | 0.833 |
| Parakeet (pure BFS, multicore) | — | 15.623 | — | 0.905 |
| Parakeet (BFS->DFS, 1T) | — | 24.999 | — | 1.010 |
| Parakeet (BFS->DFS, multicore) | — | 11.965 | — | 1.038 |
| scikit-learn (HistGB) | — | 72.764 | — | 0.103 |
| LightGBM (1 tree) | — | 4.336 | — | 0.036 |
| XGBoost (hist, 1 tree) | — | 3.234 | — | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 53.764 | — | 0.054 | — |
| Parakeet (BFS->DFS, CUDA) | 53.480 | — | 0.054 | — |
| XGBoost (CUDA hist, 1 tree) | 4.791 | — | 0.006 | — |
| Parakeet (pure BFS, 1T) | — | 9.432 | — | 0.010 |
| Parakeet (pure BFS, multicore) | — | 6.094 | — | 0.006 |
| Parakeet (BFS->DFS, 1T) | — | 9.609 | — | 0.010 |
| Parakeet (BFS->DFS, multicore) | — | 5.557 | — | 0.006 |
| scikit-learn (HistGB) | — | 57.692 | — | 0.060 |
| LightGBM (1 tree) | — | 6.906 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.869 | — | 0.010 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 38.621 | 8,453.874 | 1.863 | 8.864 |
| Parakeet (par.nn helpers) | 38.655 | 8,229.941 | 0.278 | 8.655 |
| Parakeet (par.* combinators) | 94.430 | 133,767.702 | 1.612 | 133.086 |
| CuPy | 79.058 | — | 0.721 | — |
| PyTorch (cross_entropy) | 20.817 | 704.861 | 0.036 | 0.759 |
| torch.compile | 14.053 | — | 2.047 | — |
| JAX jit | 16.641 | — | 4.892 | — |
| JAX jit (blocked logsumexp) | 23.490 | 1,572.306 | 1.329 | 1.702 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.054 | 2.173 | 0.005 / 0.523 | 96 → 87 | 6.66e-05 |
| Medium | 4.276 | 5.879 | 0.018 / 0.741 | 178 → 149 | 6.64e-05 |
| Large | 13.929 | 18.853 | 2.584 / 0.888 | 307 → 193 | 5.58e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.842 | 23.245 | 0.638 | 0.147 | 0 | 0 | — |
| Parakeet functional FP32 | 4.810 | 36.167 | 13.372 | 10.055 | 8.6e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.393 | — | 16.956 | — | 7.7e-05 | — | 90 |
| Parakeet packed TF32 | 8.518 | — | 7.222 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 1.128 | — | 12.900 | — | 7.1e-05 | — | 89 |
| Parakeet tuned TF32 | 1.054 | — | 8.833 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.689 | — | 16.597 | — | 7.6e-05 | — | 106 |
| torch.compile FP32 | 3.004 | 12.941 | 13.830 | 26.656 | 3.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.107 | — | 5.188 | — | 7e-05 | — | — |
| torch.compile SDPA TF32 | 3.682 | — | 8.630 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.983 | 29.577 | 36.912 | 1.543 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.605 | — | 12.787 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.569 | 27.992 | 9.724 | 0.732 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 2.173 | — | 5.080 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 45.490 | — | 10.920 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.734 | 175.194 | 0.038 | 0.493 | 0 | 0 | — |
| Parakeet functional FP32 | 24.569 | 293.235 | 23.332 | 24.836 | 2.4e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.532 | — | 18.721 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.475 | — | 12.457 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.742 | — | 32.569 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.276 | — | 21.416 | — | 7.8e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.643 | — | 25.546 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 8.674 | 129.646 | 10.741 | 13.760 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.155 | — | 8.231 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 5.437 | — | 9.488 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.863 | 238.816 | 49.958 | 1.287 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 7.436 | — | 16.820 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.248 | 236.680 | 15.302 | 1.122 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.879 | — | 6.735 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 311.882 | — | 27.319 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.869 | 857.215 | 0.080 | 1.809 | 0 | 0 | — |
| Parakeet functional FP32 | 102.219 | 1,497.287 | 46.223 | 49.415 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 23.622 | — | 38.771 | — | 8.1e-05 (4 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.442 | — | 20.682 | — | 8.1e-05 (6 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.719 | — | 63.775 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 13.929 | — | 41.018 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 30.090 | — | 50.794 | — | 8.2e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.611 | 670.756 | 16.104 | 17.732 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.165 | — | 11.805 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.526 | — | 10.261 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.467 | 1,036.702 | 48.941 | 2.500 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 21.266 | — | 18.223 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.054 | 1,053.206 | 17.091 | 2.232 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 18.853 | — | 8.270 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,678.586 | — | 53.450 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.5/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.974 | 0.623 |
| Parakeet TF32 PTX | 8.437 | 30.686 |
| Parakeet TF32 NVRTC | 7.524 | 27.692 |
| Parakeet TF32 nvcc | 7.756 | 27.539 |
| torch.compile FP32 | 9.966 | 13.535 |
| torch.compile TF32 | 5.090 | 7.723 |
| torch.compile SDPA TF32 | 5.300 | 7.981 |
| JAX jit FP32 | 11.165 | 54.198 |
| JAX jit TF32 | 6.063 | 17.960 |
| JAX tuned (QKV + SDPA) FP32 | 9.828 | 15.753 |
| JAX tuned (QKV + SDPA) TF32 | 4.566 | 6.684 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.863 | 1,569.698 | 0.639 | 3.220 |
| Parakeet (2D comprehension) | 25.839 | 1,439.941 | 0.445 | 1.725 |
| PyTorch (CUDA eager) | 301.654 | — | 0.432 | — |
| PyTorch (CUDA torch.compile) | 17.796 | — | 151.769 | — |
| JAX (CUDA jit) | 29.117 | — | 7.341 | — |
| Numba (parallel) | — | 1,044.020 | — | 1.984 |
| PyTorch (shifted stencil) | — | 20,563.121 | — | 22.386 |
| JAX (jit shifted stencil) | — | 2,711.243 | — | 3.291 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 63.458 | 838.531 | 2.873 | 1.357 |
| Parakeet (online parfor, O(N) mem) | 1,178.172 | 1,399.844 | 1.605 | 1.652 |
| PyTorch (CUDA eager) | 46.732 | — | 0.468 | — |
| PyTorch (CUDA torch.compile) | 16.241 | — | 39.979 | — |
| JAX (CUDA jit) | 12.501 | — | 5.581 | — |
| SciPy (cdist + logsumexp) | — | 24,382.185 | — | 25.108 |
| Numba (parallel online) | — | 1,237.338 | — | 3.256 |
| PyTorch (cdist + logsumexp) | — | 3,587.488 | — | 3.065 |
| JAX (jit + logsumexp) | — | 1,832.586 | — | 1.689 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.536 | 664.450 | 0.400 | 0.866 |
| Parakeet (NumPy vectorized) | 10.429 | 664.203 | 0.666 | 1.116 |
| PyTorch (CUDA eager) | 870.860 | — | 0.872 | — |
| JAX (CUDA jit) | 34.957 | — | 0.234 | — |
| NumPy (vectorized RK4) | — | 34,583.588 | — | 37.682 |
| Numba (parallel) | — | 736.007 | — | 1.400 |
| PyTorch (vectorized RK4) | — | 12,182.365 | — | 9.962 |
| JAX (jit + fori_loop) | — | 6,140.017 | — | 5.884 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,255.376 | 1,014.046 | 1.592 | 1.254 |
| Parakeet (par.value_and_grad) | 76.638 | 3,191.330 | 1.031 | 3.649 |
| Parakeet (closed-form grad) | 75.186 | 2,896.185 | 1.022 | 3.551 |
| PyTorch (CUDA autograd) | 42.419 | — | 0.140 | — |
| JAX (CUDA jit + value_and_grad) | 31.162 | — | 0.504 | — |
| NumPy (vectorized GD) | — | 2,790.014 | — | 2.612 |
| Numba (parallel) | — | 1,031.177 | — | 2.716 |
| PyTorch (autograd GD) | — | 4,829.578 | — | 5.745 |
| JAX (jit + value_and_grad) | — | 4,383.481 | — | 4.164 |
| scikit-learn (L-BFGS solver) | — | 692.512 | — | 0.721 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.629 | 21.091 | 0.451 | 0.673 |
| JAX (sorted segment sum) | 6.721 | — | 0.215 | — |
| Parakeet (comprehension) | — | 19.945 | — | 0.318 |
| Parakeet (loop, 1T) | — | 20.280 | — | 0.355 |
| SciPy (scipy.sparse CSR) | — | 56.967 | — | 0.058 |
| Numba (parallel) | — | 34.478 | — | 1.155 |
| PyTorch (sparse CSR mm) | — | 25.280 | — | 0.073 |
| JAX (jit segment_sum) | — | 156.838 | — | 0.420 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.644 | 1.956 | 0.452 | 0.475 |
| JAX (batched anti-diagonals) | 5.758 | — | 0.177 | — |
| Parakeet (loop, 1T) | — | 37.146 | — | 0.303 |
| Numba (parallel) | — | 1.969 | — | 1.116 |
| NumPy (anti-diagonal batched) | — | 1,068.739 | — | 1.083 |
| PyTorch (anti-diagonal batched) | — | 192.614 | — | 0.166 |
| JAX (vmap + lax.scan) | — | 58.190 | — | 0.421 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.877 | 3.157 | 0.517 | 0.320 |
| JAX (jit + lax.scan) | 3.591 | 37.721 | 0.177 | 0.250 |
| NumPy (batched vectorized) | — | 388.187 | — | 0.401 |
| Numba (parallel) | — | 3.272 | — | 1.825 |
| PyTorch (batched vectorized) | — | 62.947 | — | 0.084 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.436 | 13.019 | 0.470 | 1.885 |
| Parakeet (par.map) | 0.431 | — | 0.374 | — |
| Parakeet (comprehension) | 0.423 | 14.962 | 0.356 | 0.220 |
| PyTorch (torch.compile) | 0.158 | — | 5.440 | — |
| PyTorch (eager) | 0.666 | — | 0.076 | — |
| JAX (jit) | 0.381 | — | 0.236 | — |
| Parakeet (par operators) | — | 13.077 | — | 0.215 |
| Parakeet (loop, 1T) | — | 16.948 | — | 0.218 |
| NumPy (broadcast) | — | 181.775 | — | 0.230 |
| Numba (parallel) | — | 3.806 | — | 1.135 |
| Numba (1T) | — | 82.353 | — | 0.333 |
| PyTorch (CPU) | — | 22.299 | — | 0.083 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.282 | — | 0.355 | — |
| Parakeet (comprehension) | 0.288 | 3.705 | 0.375 | 0.197 |
| JAX (jit) | 4.248 | — | 0.139 | — |
| Parakeet (par operators) | — | 3.814 | — | 0.211 |
| Parakeet (loop, 1T) | — | 85.331 | — | 0.259 |
| NumPy (vectorized) | — | 1,367.938 | — | 1.417 |
| Numba (parallel) | — | 6.584 | — | 0.589 |
| Numba (1T) | — | 79.008 | — | 0.276 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.224 | — | 0.330 | — |
| Parakeet (NumPy) | 2.429 | 21.927 | 2.468 | 0.507 |
| Parakeet (comprehension) | 8.744 | 3.902 | 2.555 | 0.242 |
| PyTorch (torch.compile) | 0.433 | — | 1.584 | — |
| JAX (jit) | 0.534 | — | 2.298 | — |
| Parakeet (par operators) | — | 2.846 | — | 0.209 |
| Parakeet (loop, 1T) | — | 56.663 | — | 0.293 |
| NumPy (broadcast) | — | 946.860 | — | 0.944 |
| Numba (parallel) | — | 3.736 | — | 0.523 |
| PyTorch (broadcast) | — | 92.864 | — | 0.092 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 1.064 | 13.831 | 0.693 | 0.383 |
| Parakeet (par.parfor) | 28.296 | — | 0.415 | — |
| Parakeet (comprehension) | 0.910 | 17.193 | 0.458 | 0.335 |
| PyTorch (torch.compile) | 0.307 | — | 5.950 | — |
| JAX (jit) | 2.131 | — | 0.094 | — |
| Parakeet (par operators) | — | 7.721 | — | 0.277 |
| Parakeet (loop, 1T) | — | 55.731 | — | 0.325 |
| NumPy (slicing) | — | 36.214 | — | 0.028 |
| Numba (parallel) | — | 8.413 | — | 0.511 |
| PyTorch (conv2d) | — | 47.039 | — | 0.075 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 2.039 | — | 0.352 | — |
| JAX (associative_scan) | 0.869 | — | 2.049 | — |
| Parakeet (parallel scan) | — | 14.231 | — | 0.219 |
| Parakeet (SciPy lfilter) | — | 2.747 | — | 0.228 |
| Parakeet (1T) | — | 31.895 | — | 0.192 |
| SciPy (lfilter) | — | 55.341 | — | 0.057 |
| Numba (1T) | — | 18.841 | — | 0.148 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.262 | 14.562 | 1.050 | 0.491 |
| Parakeet (comprehension) | 4.232 | 21.137 | 0.901 | 0.497 |
| PyTorch (torch.compile) | 0.566 | — | 2.498 | — |
| JAX (jit) | 0.909 | — | 0.607 | — |
| Parakeet (loop, 1T) | — | 292.813 | — | 0.657 |
| NumPy (matmul + add.at) | — | 140.896 | — | 0.146 |
| Numba (parallel) | — | 12.541 | — | 3.037 |
| PyTorch (cdist + scatter) | — | 22.297 | — | 0.035 |
| scikit-learn (KMeans, 1 iter) | — | 54.436 | — | 0.102 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.5/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.228 | — | 0.624 | — |
| Parakeet (Biotite sequences to score) | 28.232 | 4.646 | 0.857 | 0.633 |
| Parakeet (score-only, multicore) | — | 1.099 | — | 0.369 |
| Parakeet (traceback, multicore) | — | 1.498 | — | 0.615 |
| Parakeet (traceback, 1T) | — | 14.420 | — | 0.568 |
| Biopython (C PairwiseAligner) | — | 15.258 | — | 0.017 |
| Biotite (Cython align_optimal) | — | 24.167 | — | 0.025 |
| parasail (C SIMD) | — | 13.013 | — | 0.013 |
| Numba (parallel) | — | 1.429 | — | 1.315 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.908 | — | 0.777 | — |
| Parakeet (list[str] to result) | 52.954 | 1.995 | 0.766 | 0.280 |
| Parakeet (pandas Arrow strings to result) | 52.428 | 1.556 | 0.538 | 0.275 |
| Parakeet (Myers, multicore) | — | 0.910 | — | 0.570 |
| Parakeet (Myers, 1T) | — | 4.485 | — | 0.229 |
| Parakeet (naive DP, multicore) | — | 4.086 | — | 0.281 |
| edlib (C++ Myers) | — | 7.711 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 4.968 | — | 0.005 |
| Numba (parallel) | — | 0.862 | — | 2.401 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.770 | — | 2.003 | — |
| PyTorch (torch.compile float32) | 0.807 | — | 4.762 | — |
| Parakeet (tiled, multicore) | — | 50.511 | — | 3.779 |
| Parakeet (tiled, 1T) | — | 55.961 | — | 0.465 |
| Parakeet (naive loop, 1T) | — | 70.898 | — | 0.272 |
| RDKit (C++ BulkTanimoto) | — | 305.553 | — | 0.302 |
| Numba (parallel) | — | 3.686 | — | 0.838 |
| SciPy (cdist jaccard) | — | 7,709.878 | — | 7.766 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.249 | — | 5.830 | — |
| Parakeet (comprehension) | 1.348 | — | 5.859 | — |
| Parakeet (Biotite atoms to result) | 3.028 | — | 5.970 | — |
| PyTorch (batched SVD) | 2.157 | 8.328 | 1.058 | 0.058 |
| Parakeet (par.map, multicore) | — | 1.475 | — | 3.442 |
| Parakeet (comprehension, multicore) | — | 1.460 | — | 3.644 |
| Parakeet (naive loop, 1T) | — | 15.822 | — | 2.260 |
| NumPy (batched SVD) | — | 27.451 | — | 0.034 |
| Biotite (batched f32) | — | 26.799 | — | 0.027 |
| Parakeet (Biotite structures to result) | — | 2.654 | — | 3.334 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.585 | — | 0.399 | — |
| PyTorch (scatter_add) | 0.975 | — | 0.041 | — |
| Parakeet (scatter, multicore) | — | 22.656 | — | 0.348 |
| Parakeet (scatter, 1T) | — | 24.872 | — | 0.228 |
| Parakeet (naive loop, 1T) | — | 19.289 | — | 0.246 |
| NumPy (6× bincount) | — | 32.128 | — | 0.035 |
| Numba (1T) | — | 7.117 | — | 0.267 |
| Numba (parallel) | — | 90.670 | — | 3.266 |
| PyTorch (scatter) | — | 16.557 | — | 0.025 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.406 | 1.518 | 0.852 | 0.465 |
| Parakeet (par.parfor) | 0.404 | 1.412 | 0.531 | 0.330 |
| Parakeet (NumPy) | 0.594 | 8.116 | 2.976 | 2.120 |
| Parakeet (Biotite atoms to result) | 3.233 | — | 7.784 | — |
| PyTorch (torch.compile) | 0.131 | — | 2.358 | — |
| JAX (jit) | 0.271 | — | 0.482 | — |
| Parakeet (loop, 1T) | — | 11.094 | — | 0.348 |
| NumPy (broadcast) | — | 35.696 | — | 0.041 |
| Biotite (dihedral) | — | 46.543 | — | 0.052 |
| Numba (parallel) | — | 1.508 | — | 1.355 |
| PyTorch (vectorized) | — | 16.945 | — | 0.021 |
| Parakeet (Biotite backbone to result) | — | 7.924 | — | 6.357 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.817 | — | 0.594 | — |
| Parakeet (filter_pairs) | 2.157 | — | 0.488 | — |
| Parakeet (Biotite atoms to result) | 4.987 | 4.766 | 0.596 | 0.423 |
| PyTorch (cdist + nonzero) | 0.977 | — | 0.056 | — |
| Parakeet (cell list, multicore) | — | 2.126 | — | 0.924 |
| Parakeet (filtered comprehension) | — | 2.335 | — | 0.359 |
| Parakeet (par.filter_pairs) | — | 3.554 | — | 0.322 |
| Parakeet (loop, 1T) | — | 16.687 | — | 0.330 |
| SciPy (cKDTree.query_pairs) | — | 6.191 | — | 0.008 |
| Biotite (CellList) | — | 8.652 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 5.489 | — | 1.851 |
| SciPy (cdist full matrix) | — | 124.576 | — | 0.134 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 176.847 | 213.600 | 0.953 | 0.726 |
| Parakeet (FASTQ text pairs to result) | 270.211 | 207.949 | 1.007 | 0.615 |
| Parakeet (read comprehension) | — | 213.640 | — | 0.778 |
| Parakeet (rolling loop, 1T) | — | 598.639 | — | 1.058 |
| Numba (parallel rolling) | — | 541.579 | — | 3.995 |
| Biotite (KmerAlphabet) | — | 5,131.857 | — | 12.103 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.525 | — | 1.197 | — |
| Parakeet (list[str] to result) | 9.071 | 5.253 | 0.370 | 0.259 |
| Parakeet (packed, multicore) | — | 1.780 | — | 0.992 |
| Parakeet (packed, 1T) | — | 10.216 | — | 0.653 |
| Numba (same unitig scoring, parallel) | — | 1.811 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 11.279 | — | 1.176 | — |
| Parakeet (list[str] to abundance) | 66.790 | 90.809 | 1.243 | 0.901 |
| Parakeet (rolling EC + EM, multicore) | — | 10.388 | — | 0.792 |
| Parakeet (k-mer + EM, multicore) | — | 138.463 | — | 0.719 |
| Parakeet (rolling EC + EM, 1T) | — | 83.375 | — | 0.728 |
| salmon quant (C++ CLI, multithreaded) | — | 1,032.780 | — | 1.034 |
| Numba (parallel EC + EM) | — | 74.812 | — | 5.209 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 3.684 | 1.924 |
| Parakeet (1T) | 24.924 | 0.028 |
| Numba (parallel, 32T) | 12.221 | 13.219 |
| isovar (openvax Python) | 15,625.769 | 16.609 |
| Python (pure reference) | 2,517.616 | 2.486 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic and indicator columns also have eager pandas references.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.388 | 1.915 | 0.720 | 0.549 |
| Parakeet (pandas, dense keys) | 2.087 | 4.047 | 0.594 | 0.916 |
| Parakeet (SeriesGroupBy .agg) | 2.109 | 3.631 | 0.460 | 0.634 |
| Parakeet (pandas, dynamic keys) | 17.651 | 28.866 | 0.970 | 0.858 |
| Parakeet (direct pd.DataFrame) | 18.550 | 53.405 | 0.027 | 0.056 |
| pandas (eager) | — | 20.048 | — | 0.026 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 49.514 | 49.247 | 0.885 | 0.722 |
| Parakeet (direct pd.DataFrame) | 55.780 | 51.778 | 0.052 | 0.062 |
| pandas (eager) | — | 16.303 | — | 0.028 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.374 | 15.233 | 0.786 | 0.941 |
| Parakeet (direct pd.DataFrame) | 14.528 | 19.862 | 0.016 | 0.021 |
| pandas (eager) | — | 8.096 | — | 0.012 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.508 | 2.760 | 0.336 | 0.329 |
| Parakeet (direct pd.DataFrame) | 4.992 | 7.115 | 0.009 | 0.008 |
| pandas (eager) | — | 4.785 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.048 | 2.526 | 0.348 | 0.547 |
| Parakeet (direct pd.Series) | 8.957 | 4.589 | 0.012 | 0.004 |
| pandas (eager) | — | 20.683 | — | 0.034 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.122 | 21.967 | 0.638 | 0.510 |
| Parakeet (direct pd.Series) | 16.758 | 8.521 | 0.015 | 0.024 |
| pandas (eager) | — | 28.362 | — | 0.029 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.253 | 2.545 | 0.372 | 0.593 |
| Parakeet (direct pd.Series Arrow) | 1.704 | 2.774 | 0.004 | 0.004 |
| pandas (eager, object str) | — | 17.872 | — | 0.021 |
| pandas (eager, pyarrow str) | — | 18.432 | — | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.022 | 11.600 | 0.458 | 0.652 |
| Parakeet (direct pd.Series Float64) | 12.339 | 12.019 | 0.015 | 0.011 |
| pandas (eager) | — | 27.920 | — | 0.030 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.835 | 4.889 | 0.346 | 0.368 |
| Parakeet (direct pd.DataFrame) | 5.562 | 9.038 | 0.008 | 0.011 |
| pandas (eager) | — | 25.375 | — | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.036 | 0.575 | 0.299 | 0.205 |
| Python class + NumPy (eager) | — | 2.109 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.555 | 2.555 | 0.225 | 0.168 |
| Parakeet (Alphabet LUT) | 1.620 | 1.181 | 0.212 | 0.181 |
| Parakeet (loop) | 1.130 | — | 0.205 | — |
| Parakeet (loop, 1T) | — | 0.734 | — | 0.217 |
| NumPy (broadcast) | — | 16.485 | — | 0.015 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 4.231 | 5.647 | 0.304 | 0.296 |
| pandas (eager) | — | 6.440 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.154 | 2.235 | 0.360 | 0.387 |
| pandas (eager) | — | 5.468 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.549 | 0.557 |
| Parakeet (comprehension) | 0.575 | 0.355 |
| Parakeet (par.* combinators) | 0.601 | 0.351 |
| Parakeet (par.map) | 0.646 | 0.344 |
| Parakeet (for loop) | 0.604 | 0.356 |
| Numba (parallel) | 0.298 | 0.995 |
| Faiss (IndexFlatL2) | 0.053 | 0.004 |
| SciPy (cKDTree) | 7.684 | 0.009 |
| scikit-learn (brute) | 1.064 | 0.021 |
| PyKeOps | 0.077 | 4.650 |
| PyTorch (cdist) | 0.377 | 0.016 |
| NumPy | 13.495 | 0.018 |
| JAX jit (blocked GEMM) | 0.623 | 0.209 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.349 | 0.417 |
| Parakeet (par.nn helpers) | 1.411 | 0.298 |
| Parakeet (comprehension) | 0.833 | 0.253 |
| Parakeet (par.* combinators) | 1.369 | 0.283 |
| Parakeet (for loop) | 3.447 | 0.292 |
| Numba (parallel) | 0.709 | 1.586 |
| PyKeOps | 0.202 | 4.425 |
| SciPy (cdist) | 1.253 | 0.004 |
| PyTorch (cdist) | 0.649 | 0.007 |
| NumPy | 15.127 | 0.013 |
| JAX jit (blocked GEMM) | 2.347 | 0.093 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.506 | 0.003 |
| Parakeet (comprehension) | 1.489 | 0.002 |
| Parakeet (par.* combinators) | 1.505 | 0.002 |
| Parakeet (par.map) | 1.525 | 0.002 |
| Parakeet (for loop) | 1.467 | 0.001 |
| Numba (parallel) | 4.432 | 0.004 |
| Faiss (IndexFlatL2) | 0.713 | 0.003 |
| SciPy (cKDTree) | 12.921 | 0.019 |
| scikit-learn (brute) | 17.304 | 0.018 |
| PyKeOps | 2.164 | 0.007 |
| PyTorch (cdist) | 1.359 | 0.015 |
| NumPy | 283.540 | 0.284 |
| JAX jit (blocked GEMM) | 5.151 | 0.088 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.835 | 0.006 |
| Parakeet (par.nn helpers) | 4.697 | 0.005 |
| Parakeet (comprehension) | 3.267 | 0.003 |
| Parakeet (par.* combinators) | 4.730 | 0.005 |
| Parakeet (for loop) | 19.260 | 0.017 |
| Numba (parallel) | 5.533 | 0.007 |
| PyKeOps | 4.057 | 0.008 |
| SciPy (cdist) | 88.412 | 0.086 |
| PyTorch (cdist) | 27.618 | 0.042 |
| NumPy | 335.680 | 0.322 |
| JAX jit (blocked GEMM) | 10.718 | 0.128 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.291 | 0.294 |
| Parakeet (par.nn helpers) | 2.355 | 0.291 |
| Parakeet (par.* combinators) | 10.374 | 0.886 |
| PyTorch SDPA | 0.321 | 0.004 |
| NumPy | 5.743 | 0.009 |
| JAX jit (causal SDPA) | 3.644 | 0.099 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.390 | 0.277 |
| Parakeet (par.nn helpers) | 2.322 | 0.286 |
| Parakeet (par.* combinators) | 35.910 | 0.264 |
| PyTorch (cross_entropy) | 0.339 | 0.004 |
| NumPy | 7.402 | 0.011 |
| JAX jit (blocked logsumexp) | 3.319 | 0.151 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.703 | 0.257 |
| Parakeet (comprehension) | 0.708 | 0.252 |
| Parakeet (NumPy broadcast) | 0.754 | 0.257 |
| Parakeet (for loop) | 0.738 | 0.250 |
| Numba (parallel) | 0.551 | 2.157 |
| Numba (serial) | 0.231 | 0.360 |
| PyTorch (scatter_add) | 0.410 | 0.001 |
| NumPy | 0.637 | 0.001 |
| JAX jit (segment sum) | 0.785 | 0.090 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.29.5 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`f4641bf5877a`](https://github.com/iskandr/parakeet/commit/f4641bf5877a52406cc3ca59fe346a6ed18f3432).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-gAjdvHwPaZkQQxjnQGIHof) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-iIsCxkCGJaKOOU2FHeE8Qu) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-HcAozzsiIwWqaKEbCmcjHR) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-2Oh3d9TKywFwgzIChHHJMD) · [local_containers](https://modal.com/apps/iskandr/main/ap-Hs7jufggO4BbtMNdsDtZeY) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-fJA1WB38UZiDaHxtiyjzqd) · [index_networks](https://modal.com/apps/iskandr/main/ap-0Epb3uqyoXILYth9hBJbNR) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-V5tv4Oup85byxvFvvusl6a) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-moTs3jczrucYBL4XymNrea) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-9mFjoYiJCllB8ibnv6mrbs) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-Uk0rUJcLQz2XpRNP7FlRrg) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-YpdPl0tcXT2TamiRcqXWYk) · [pandas](https://modal.com/apps/iskandr/main/ap-S714JKmJ4mnXsUd2rAGVfK) · [torch_interop](https://modal.com/apps/iskandr/main/ap-O5OAoZL6GWphl7095ZDZGM) · [nanogpt](https://modal.com/apps/iskandr/main/ap-AL14EnUJyHCGC2eld6qP9w) · [trees](https://modal.com/apps/iskandr/main/ap-8YRALsuqMQJBPG3RSNKQRo) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-7xpjtA9XO81BVa9qSAutC9)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-fufstOKbjhTcyIwPsogYCN) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-vu1TnQ1Yszis0TRvBX2yJg) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-hyNRiHiGgPemoN6Rjlg5W8) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-hUvVp9EQLMA29wDdACV7Ax) · [local_containers](https://modal.com/apps/iskandr/main/ap-xUu1yzhxA8QdkJi2pftzI5) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-iUa2oMOLvhtuDjYv2e9KYX) · [index_networks](https://modal.com/apps/iskandr/main/ap-zqPZzEj0A7GY581xq73srI) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-F1dCI6dAjgwF4NpN7UpS38) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-t7BBiLCilXn8cp6RvAjlgn) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-vG9POWRka4eSuLjgq4s1Ob) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-tqjEsLAmmO1QlyktkMrHJY) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-CS7pgokSgjdiViXn7q6wEq) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-1J6phzd0Yrn2i5VSY4Ed7M) · [torch_interop](https://modal.com/apps/iskandr/main/ap-xJBhLi8OzX7Kn5MghThjju) · [nanogpt](https://modal.com/apps/iskandr/main/ap-gHPp0QqblU7Y0qVt0887iJ) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-e7PoPJcrqhewDMbSJMDkaD)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.5/benchmarks)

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
| Parakeet (planned) | 0.243 | 0.545 | 0.813 | 0.439 |
| Parakeet (source order) | 214.227 | 7.042 | 1.162 | 0.211 |
| JAX jit (factored) | 0.218 | 0.854 | 0.227 | 0.160 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.204 | 0.730 | 0.510 | 0.194 |
| Parakeet (source order) | 0.755 | 0.567 | 0.417 | 0.175 |
| JAX jit (factored) | 0.194 | 0.218 | 0.179 | 0.095 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.176 | 0.431 | 0.525 | 0.207 |
| Parakeet (source order) | 1.014 | 1.008 | 0.560 | 0.197 |
| JAX jit (factored) | 0.312 | 0.552 | 0.180 | 0.071 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.328 | 0.943 | 0.741 | 0.180 |
| Parakeet (separate projections) | 0.364 | 0.966 | 0.681 | 0.009 |
| JAX jit (factored) | 0.512 | 2.908 | 3.892 | 0.069 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.326 | 2.883 | 0.577 | 0.684 |
| JAX jit (sorted segment reductions) | 0.425 | 6.146 | 0.283 | 0.475 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.731 | 1.002 | 0.493 | 0.392 |
| JAX jit (rolling hyperplanes) | 3.389 | 1.783 | 0.264 | 0.246 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.856 | 1.775 | 0.340 | 0.504 |
| Parakeet (Arrow input) | 4.765 | 5.750 | 0.241 | 0.220 |
| pandas Categorical | — | 0.043 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.196 | 1.303 | 0.192 | 0.175 |
| JAX jit (static dictionary) | 0.164 | 0.384 | 0.078 | 0.092 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.307 | 1.531 | 0.395 | 0.724 |
| JAX jit (packed gather) | 0.282 | 1.076 | 0.134 | 0.235 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.598 | 14.307 | 0.004 | 0.607 |
| PyTorch eager | 0.394 | 2.914 | 0.001 | 0.002 |
| torch.compile | 0.367 | 0.485 | 1.322 | 2.329 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 12.674 | 240.304 | 17.227 | 19.994 |
| PyTorch eager | 5.133 | 38.871 | 0.007 | 0.043 |
| torch.compile | 2.005 | 17.812 | 8.655 | 7.026 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.735 | 1.802 | 1.712 | 0.557 |
| PyTorch eager | 0.066 | 0.321 | 0.142 | 0.036 |
| torch.compile | 0.110 | 0.319 | 4.678 | 20.193 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.637 | 2.624 | 2.485 | 0.825 |
| xarray with CuPy | 0.586 | — | 0.449 | — |
| xarray with NumPy | — | 4.172 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.153 | 2.934 | 0.735 | 1.161 |
| xarray with CuPy | 0.865 | — | 0.149 | — |
| xarray with NumPy | — | 9.320 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.387 | 2.437 | 0.518 | 0.311 |
| CuPy sparse | 0.606 | — | 10.916 | — |
| SciPy sparse | — | 6.346 | — | 0.007 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.614 | 1.673 | 0.550 | 0.344 |
| CuPy | 1.824 | — | 7.268 | — |
| Parakeet (Arrow batch to result) | 2.123 | 2.943 | 0.003 | 0.003 |
| NumPy | — | 0.674 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 4.589 | 19.135 | 2.107 | 1.017 |
| CuPy | 0.785 | — | 5.455 | — |
| NumPy | — | 4.181 | — | 0.007 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.796 | 1.149 | 1.281 | 0.921 |
| CuPy | 0.723 | — | 5.959 | — |
| NumPy | — | 5.455 | — | 0.006 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.368 | 1.438 | 0.904 | 0.614 |
| CuPy | 0.419 | — | 1.013 | — |
| NumPy | — | 0.712 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.260 | 1.295 | 1.230 | 0.454 |
| CuPy | 0.245 | — | 0.274 | — |
| NumPy | — | 0.468 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.408 | 2.172 | 0.802 | 0.700 |
| CuPy | 0.714 | — | 0.085 | — |
| NumPy | — | 1.283 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.256 | 0.904 | 0.292 | 0.264 |
| CuPy | 0.100 | — | 0.390 | — |
| NumPy | — | 0.344 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.289 | 0.451 | 0.202 | 0.191 |
| RDKit bulk (CPU) | 0.023 | 0.025 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.334 | 9.299 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 4.976 | 5.586 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.5/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.283 | 0.678 | 0.383 | 0.500 |
| CuPy | 0.496 | — | 5.527 | — |
| NumPy | — | 7.103 | — | 0.011 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.327 | 0.400 | 0.259 | 0.197 |
| CuPy | 0.277 | — | 0.186 | — |
| NumPy | — | 0.975 | — | 0.001 |

<!-- end measurements -->
