# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.6 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.6) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.705 | 406.974 | 0.664 | 1.085 |
| Parakeet (comprehension) | 29.695 | 461.474 | 0.592 | 0.836 |
| Parakeet (par.* combinators) | 31.572 | 401.808 | 0.583 | 0.866 |
| Parakeet (par.map) | 29.704 | 415.473 | 0.231 | 0.787 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.145 | — | 0.227 | — |
| torch.compile | 19.244 | — | 5.300 | — |
| torch.compile (broadcast) | 79.873 | — | 6.831 | — |
| JAX jit | 129.978 | — | 0.314 | — |
| JAX jit (blocked GEMM) | 24.850 | 682.947 | 1.867 | 1.530 |
| Faiss (IndexFlatL2) | 17.599 | 1,091.944 | 0.089 | 1.514 |
| PyKeOps | 42.703 | 1,206.672 | 0.191 | 6.298 |
| Numba (parallel) | — | 1,723.376 | — | 2.871 |
| SciPy (cKDTree) | — | 8,716.837 | — | 8.886 |
| scikit-learn (brute) | — | 9,845.882 | — | 9.826 |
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
| Parakeet (NumPy style) · untiled | 6.388 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.142 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.403 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.160 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.148 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.211 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.155 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.220 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.140 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.446 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.167 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.443 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.522 | 1,777.139 | 1.899 | 2.352 |
| Parakeet (par.nn helpers) | 68.563 | 1,796.986 | 0.332 | 2.091 |
| Parakeet (comprehension) | 68.826 | 1,408.726 | 0.992 | 1.765 |
| Parakeet (par.* combinators) | 68.418 | 1,793.267 | 0.328 | 2.093 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.779 | — | 0.093 | — |
| torch.compile | 37.324 | — | 3.803 | — |
| torch.compile (broadcast) | 98.806 | — | 3.078 | — |
| JAX jit | 150.035 | — | 7.341 | — |
| JAX jit (blocked GEMM) | 50.249 | 3,843.485 | 1.561 | 4.894 |
| PyKeOps | 46.714 | 2,248.381 | 0.140 | 7.021 |
| Numba (parallel) | — | 2,319.749 | — | 3.858 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.802 | 2,705.692 | 2.322 | 2.978 |
| Parakeet (par.nn helpers) | 27.835 | 2,695.524 | 0.347 | 3.091 |
| Parakeet (par.* combinators) | 46.479 | 5,387.047 | 2.934 | 6.487 |
| CuPy | 125.607 | — | 4.848 | — |
| PyTorch SDPA | 14.266 | 202.860 | 0.066 | 0.194 |
| torch.compile | 14.326 | — | 0.115 | — |
| JAX jit | 23.515 | — | 3.455 | — |
| JAX jit (causal SDPA) | 23.606 | 1,749.206 | 0.488 | 2.003 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 11.575 | 9.189 | 0.412 | 0.289 |
| Parakeet (comprehension) | 11.580 | 10.580 | 0.367 | 0.275 |
| Parakeet (NumPy broadcast) | 11.568 | 11.177 | 0.273 | 0.267 |
| Parakeet (for loop) | 11.579 | 11.164 | 0.308 | 0.266 |
| CuPy | 22.720 | — | 0.872 | — |
| PyTorch (scatter_add) | 22.693 | 70.607 | 0.060 | 0.069 |
| torch.compile | 11.377 | — | 0.806 | — |
| JAX jit | 12.179 | — | 0.151 | — |
| JAX jit (segment sum) | 21.413 | 54.633 | 0.142 | 0.143 |
| Numba (parallel) | — | 9.828 | — | 2.006 |
| Numba (serial) | — | 39.143 | — | 0.579 |
| NumPy | — | 124.118 | — | 0.127 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 92.643 | — | 1.478 | — |
| Parakeet (BFS->DFS, CUDA) | 92.809 | — | 1.201 | — |
| XGBoost (CUDA hist, 1 tree) | 4.683 | — | 0.054 | — |
| Parakeet (pure BFS, 1T) | — | 25.058 | — | 0.934 |
| Parakeet (pure BFS, multicore) | — | 13.722 | — | 1.007 |
| Parakeet (BFS->DFS, 1T) | — | 26.869 | — | 1.135 |
| Parakeet (BFS->DFS, multicore) | — | 14.868 | — | 1.262 |
| scikit-learn (HistGB) | — | 80.396 | — | 0.139 |
| LightGBM (1 tree) | — | 4.880 | — | 0.037 |
| XGBoost (hist, 1 tree) | — | 3.373 | — | 0.018 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 52.779 | — | 0.053 | — |
| Parakeet (BFS->DFS, CUDA) | 52.589 | — | 0.053 | — |
| XGBoost (CUDA hist, 1 tree) | 4.655 | — | 0.005 | — |
| Parakeet (pure BFS, 1T) | — | 9.995 | — | 0.012 |
| Parakeet (pure BFS, multicore) | — | 6.817 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | — | 10.363 | — | 0.011 |
| Parakeet (BFS->DFS, multicore) | — | 6.540 | — | 0.008 |
| scikit-learn (HistGB) | — | 65.282 | — | 0.196 |
| LightGBM (1 tree) | — | 6.587 | — | 0.027 |
| XGBoost (hist, 1 tree) | — | 2.959 | — | 0.028 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.937 | 8,726.378 | 1.450 | 11.134 |
| Parakeet (par.nn helpers) | 37.937 | 8,605.762 | 0.240 | 9.245 |
| Parakeet (par.* combinators) | 88.610 | 141,331.777 | 1.450 | 142.407 |
| CuPy | 77.549 | — | 0.591 | — |
| PyTorch (cross_entropy) | 20.904 | 691.692 | 0.021 | 0.740 |
| torch.compile | 13.844 | — | 1.622 | — |
| JAX jit | 16.191 | — | 4.830 | — |
| JAX jit (blocked logsumexp) | 22.794 | 1,559.066 | 1.206 | 1.697 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.003 | 2.006 | 0.038 / 0.381 | 96 → 87 | 6.69e-05 |
| Medium | 3.646 | 5.298 | 0.019 / 0.634 | 178 → 149 | 6.61e-05 |
| Large | 14.411 | 16.901 | 0.038 / 0.975 | 307 → 193 | 5.61e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.102 | 29.198 | 0.640 | 0.168 | 0 | 0 | — |
| Parakeet functional FP32 | 4.382 | 42.076 | 14.046 | 10.953 | 1.2e-07 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.635 | — | 19.055 | — | 7.7e-05 | — | 90 |
| Parakeet packed TF32 | 7.393 | — | 7.523 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 1.060 | — | 13.757 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 1.003 | — | 9.366 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.857 | — | 18.561 | — | 7.6e-05 | — | 106 |
| torch.compile FP32 | 3.576 | 16.050 | 16.638 | 25.529 | 9.2e-08 | 1e-07 | — |
| torch.compile TF32 | 3.588 | — | 6.187 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 3.313 | — | 9.555 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.734 | 34.027 | 40.116 | 1.798 | 1.2e-07 | 1.4e-07 | — |
| JAX jit TF32 | 2.558 | — | 13.266 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.233 | 31.018 | 10.608 | 0.781 | 1.2e-07 | 1.3e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 2.006 | — | 5.212 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 44.106 | — | 12.261 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 16.126 | 232.468 | 0.139 | 0.557 | 0 | 0 | — |
| Parakeet functional FP32 | 23.759 | 495.166 | 24.234 | 29.782 | 2.2e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 6.982 | — | 19.867 | — | 7.9e-05 | — | 161 |
| Parakeet packed TF32 | 48.824 | — | 13.194 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 4.847 | — | 36.568 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 3.646 | — | 22.024 | — | 7.8e-05 | — | 149 |
| Parakeet nn.Module TF32 | 9.854 | — | 26.992 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.426 | 175.936 | 12.505 | 13.695 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 5.874 | — | 9.797 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 6.205 | — | 10.337 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.158 | 268.841 | 51.761 | 1.348 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.608 | — | 17.553 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.479 | 270.729 | 15.968 | 1.213 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.298 | — | 7.345 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 461.284 | — | 33.987 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.214 | 1,076.402 | 0.063 | 1.714 | 0 | 0 | — |
| Parakeet functional FP32 | 103.404 | 1,724.796 | 55.766 | 56.912 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 25.073 | — | 47.701 | — | 8.1e-05 (4 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 151.577 | — | 26.418 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.830 | — | 72.987 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 14.411 | — | 45.869 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 28.465 | — | 60.092 | — | 8.2e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.601 | 686.433 | 17.326 | 19.385 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.828 | — | 13.365 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.993 | — | 11.756 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.784 | 1,230.241 | 55.194 | 2.386 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.223 | — | 19.039 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 44.615 | 1,330.164 | 17.379 | 2.471 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 16.901 | — | 8.750 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,887.806 | — | 58.268 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.6/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 10.943 | 0.521 |
| Parakeet TF32 PTX | 7.215 | 28.303 |
| Parakeet TF32 NVRTC | 6.936 | 26.784 |
| Parakeet TF32 nvcc | 6.974 | 26.337 |
| torch.compile FP32 | 8.275 | 12.159 |
| torch.compile TF32 | 4.842 | 7.165 |
| torch.compile SDPA TF32 | 5.424 | 7.459 |
| JAX jit FP32 | 9.144 | 48.145 |
| JAX jit TF32 | 5.183 | 16.569 |
| JAX tuned (QKV + SDPA) FP32 | 8.978 | 14.480 |
| JAX tuned (QKV + SDPA) TF32 | 4.041 | 6.481 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.998 | 1,337.055 | 0.409 | 3.217 |
| Parakeet (2D comprehension) | 25.367 | 1,048.963 | 0.299 | 1.337 |
| PyTorch (CUDA eager) | 301.791 | — | 0.378 | — |
| PyTorch (CUDA torch.compile) | 17.109 | — | 79.104 | — |
| JAX (CUDA jit) | 29.863 | — | 4.396 | — |
| Numba (parallel) | — | 1,057.139 | — | 2.026 |
| PyTorch (shifted stencil) | — | 20,815.956 | — | 17.853 |
| JAX (jit shifted stencil) | — | 5,296.566 | — | 4.900 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 46.200 | 783.154 | 1.700 | 1.349 |
| Parakeet (online parfor, O(N) mem) | 1,173.701 | 1,238.255 | 1.453 | 1.539 |
| PyTorch (CUDA eager) | 46.602 | — | 0.263 | — |
| PyTorch (CUDA torch.compile) | 16.061 | — | 18.645 | — |
| JAX (CUDA jit) | 12.319 | — | 4.057 | — |
| SciPy (cdist + logsumexp) | — | 24,471.657 | — | 25.564 |
| Numba (parallel online) | — | 1,203.143 | — | 3.357 |
| PyTorch (cdist + logsumexp) | — | 2,658.515 | — | 2.852 |
| JAX (jit + logsumexp) | — | 1,407.756 | — | 1.996 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.460 | 708.995 | 0.237 | 0.841 |
| Parakeet (NumPy vectorized) | 10.027 | 637.772 | 0.428 | 1.070 |
| PyTorch (CUDA eager) | 871.401 | — | 0.872 | — |
| JAX (CUDA jit) | 34.545 | — | 0.156 | — |
| NumPy (vectorized RK4) | — | 35,767.591 | — | 38.321 |
| Numba (parallel) | — | 631.553 | — | 1.349 |
| PyTorch (vectorized RK4) | — | 9,801.433 | — | 9.691 |
| JAX (jit + fori_loop) | — | 4,771.291 | — | 4.971 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 832.918 | 940.359 | 1.077 | 1.260 |
| Parakeet (par.value_and_grad) | 74.956 | 2,992.719 | 0.693 | 3.454 |
| Parakeet (closed-form grad) | 74.364 | 3,105.233 | 0.708 | 3.222 |
| PyTorch (CUDA autograd) | 35.248 | — | 0.096 | — |
| JAX (CUDA jit + value_and_grad) | 31.293 | — | 0.357 | — |
| NumPy (vectorized GD) | — | 2,902.030 | — | 2.746 |
| Numba (parallel) | — | 1,202.478 | — | 2.470 |
| PyTorch (autograd GD) | — | 6,130.997 | — | 6.223 |
| JAX (jit + value_and_grad) | — | 5,099.059 | — | 4.730 |
| scikit-learn (L-BFGS solver) | — | 648.044 | — | 0.671 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.312 | 22.794 | 0.290 | 0.733 |
| JAX (sorted segment sum) | 6.647 | — | 0.146 | — |
| Parakeet (comprehension) | — | 23.396 | — | 0.332 |
| Parakeet (loop, 1T) | — | 23.816 | — | 0.351 |
| SciPy (scipy.sparse CSR) | — | 57.818 | — | 0.063 |
| Numba (parallel) | — | 37.519 | — | 1.185 |
| PyTorch (sparse CSR mm) | — | 25.301 | — | 0.074 |
| JAX (jit segment_sum) | — | 164.161 | — | 0.453 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.540 | 1.948 | 0.305 | 0.389 |
| JAX (batched anti-diagonals) | 3.787 | — | 0.128 | — |
| Parakeet (loop, 1T) | — | 28.309 | — | 0.257 |
| Numba (parallel) | — | 2.006 | — | 1.135 |
| NumPy (anti-diagonal batched) | — | 1,046.636 | — | 1.053 |
| PyTorch (anti-diagonal batched) | — | 181.872 | — | 0.167 |
| JAX (vmap + lax.scan) | — | 60.485 | — | 0.420 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.291 | 2.660 | 0.343 | 0.285 |
| JAX (jit + lax.scan) | 3.007 | 35.753 | 0.119 | 0.247 |
| NumPy (batched vectorized) | — | 374.522 | — | 0.392 |
| Numba (parallel) | — | 3.445 | — | 1.703 |
| PyTorch (batched vectorized) | — | 83.875 | — | 0.091 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.538 | 22.970 | 0.301 | 1.989 |
| Parakeet (par.map) | 0.488 | — | 0.240 | — |
| Parakeet (comprehension) | 0.455 | 19.891 | 0.228 | 0.260 |
| PyTorch (torch.compile) | 0.126 | — | 2.256 | — |
| PyTorch (eager) | 0.659 | — | 0.056 | — |
| JAX (jit) | 0.274 | — | 0.143 | — |
| Parakeet (par operators) | — | 17.242 | — | 0.245 |
| Parakeet (loop, 1T) | — | 17.630 | — | 0.243 |
| NumPy (broadcast) | — | 168.434 | — | 0.194 |
| Numba (parallel) | — | 4.442 | — | 1.175 |
| Numba (1T) | — | 90.153 | — | 0.420 |
| PyTorch (CPU) | — | 59.113 | — | 0.161 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.195 | — | 0.229 | — |
| Parakeet (comprehension) | 0.202 | 4.011 | 0.246 | 0.229 |
| JAX (jit) | 4.206 | — | 0.096 | — |
| Parakeet (par operators) | — | 4.012 | — | 0.269 |
| Parakeet (loop, 1T) | — | 92.278 | — | 0.293 |
| NumPy (vectorized) | — | 912.004 | — | 0.881 |
| Numba (parallel) | — | 7.077 | — | 0.691 |
| Numba (1T) | — | 86.018 | — | 0.303 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.109 | — | 0.214 | — |
| Parakeet (NumPy) | 2.346 | 27.351 | 1.581 | 0.592 |
| Parakeet (comprehension) | 8.514 | 4.385 | 1.606 | 0.274 |
| PyTorch (torch.compile) | 0.394 | — | 0.980 | — |
| JAX (jit) | 0.433 | — | 1.549 | — |
| Parakeet (par operators) | — | 2.818 | — | 0.235 |
| Parakeet (loop, 1T) | — | 63.717 | — | 0.327 |
| NumPy (broadcast) | — | 1,107.960 | — | 1.118 |
| Numba (parallel) | — | 3.844 | — | 0.632 |
| PyTorch (broadcast) | — | 107.549 | — | 0.111 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.952 | 17.822 | 0.456 | 0.429 |
| Parakeet (par.parfor) | 24.291 | — | 0.277 | — |
| Parakeet (comprehension) | 0.726 | 17.824 | 0.297 | 0.398 |
| PyTorch (torch.compile) | 0.275 | — | 2.642 | — |
| JAX (jit) | 2.090 | — | 0.055 | — |
| Parakeet (par operators) | — | 9.365 | — | 0.323 |
| Parakeet (loop, 1T) | — | 63.177 | — | 0.393 |
| NumPy (slicing) | — | 28.684 | — | 0.034 |
| Numba (parallel) | — | 9.784 | — | 0.571 |
| PyTorch (conv2d) | — | 101.151 | — | 0.096 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.499 | — | 0.230 | — |
| JAX (associative_scan) | 0.776 | — | 1.277 | — |
| Parakeet (parallel scan) | — | 22.766 | — | 0.264 |
| Parakeet (SciPy lfilter) | — | 4.530 | — | 0.271 |
| Parakeet (1T) | — | 37.081 | — | 0.232 |
| SciPy (lfilter) | — | 62.350 | — | 0.063 |
| Numba (1T) | — | 22.522 | — | 0.179 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.056 | 14.746 | 0.681 | 0.599 |
| Parakeet (comprehension) | 4.055 | 17.390 | 0.579 | 0.575 |
| PyTorch (torch.compile) | 0.355 | — | 1.412 | — |
| JAX (jit) | 0.809 | — | 0.371 | — |
| Parakeet (loop, 1T) | — | 327.215 | — | 0.789 |
| NumPy (matmul + add.at) | — | 138.334 | — | 0.136 |
| Numba (parallel) | — | 13.764 | — | 3.357 |
| PyTorch (cdist + scatter) | — | 23.925 | — | 0.057 |
| scikit-learn (KMeans, 1 iter) | — | 56.811 | — | 0.118 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.6/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.070 | — | 0.404 | — |
| Parakeet (Biotite sequences to score) | 26.481 | 4.911 | 0.513 | 0.647 |
| Parakeet (score-only, multicore) | — | 1.312 | — | 0.413 |
| Parakeet (traceback, multicore) | — | 1.692 | — | 0.650 |
| Parakeet (traceback, 1T) | — | 15.224 | — | 0.633 |
| Biopython (C PairwiseAligner) | — | 16.197 | — | 0.019 |
| Biotite (Cython align_optimal) | — | 24.414 | — | 0.026 |
| parasail (C SIMD) | — | 13.082 | — | 0.013 |
| Numba (parallel) | — | 1.481 | — | 1.451 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 1.140 | — | 0.505 | — |
| Parakeet (list[str] to result) | 44.542 | 2.279 | 0.481 | 0.309 |
| Parakeet (pandas Arrow strings to result) | 44.888 | 1.852 | 0.315 | 0.303 |
| Parakeet (Myers, multicore) | — | 0.789 | — | 0.653 |
| Parakeet (Myers, 1T) | — | 5.602 | — | 0.257 |
| Parakeet (naive DP, multicore) | — | 4.704 | — | 0.308 |
| edlib (C++ Myers) | — | 7.366 | — | 0.008 |
| rapidfuzz (C++ SIMD) | — | 5.176 | — | 0.005 |
| Numba (parallel) | — | 0.923 | — | 3.071 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.695 | — | 1.317 | — |
| PyTorch (torch.compile float32) | 0.747 | — | 2.127 | — |
| Parakeet (tiled, multicore) | — | 35.425 | — | 4.113 |
| Parakeet (tiled, 1T) | — | 56.910 | — | 0.475 |
| Parakeet (naive loop, 1T) | — | 74.139 | — | 0.275 |
| RDKit (C++ BulkTanimoto) | — | 382.983 | — | 0.368 |
| Numba (parallel) | — | 3.684 | — | 0.944 |
| SciPy (cdist jaccard) | — | 7,962.575 | — | 7.811 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.019 | — | 3.563 | — |
| Parakeet (comprehension) | 1.087 | — | 3.742 | — |
| Parakeet (Biotite atoms to result) | 1.927 | — | 3.881 | — |
| PyTorch (batched SVD) | 1.589 | 7.042 | 0.676 | 0.048 |
| Parakeet (par.map, multicore) | — | 1.512 | — | 3.442 |
| Parakeet (comprehension, multicore) | — | 1.453 | — | 3.736 |
| Parakeet (naive loop, 1T) | — | 15.585 | — | 2.156 |
| NumPy (batched SVD) | — | 26.418 | — | 0.027 |
| Biotite (batched f32) | — | 26.296 | — | 0.026 |
| Parakeet (Biotite structures to result) | — | 2.667 | — | 3.142 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.436 | — | 0.257 | — |
| PyTorch (scatter_add) | 0.820 | — | 0.027 | — |
| Parakeet (scatter, multicore) | — | 17.240 | — | 0.345 |
| Parakeet (scatter, 1T) | — | 22.351 | — | 0.237 |
| Parakeet (naive loop, 1T) | — | 19.920 | — | 0.250 |
| NumPy (6× bincount) | — | 35.198 | — | 0.038 |
| Numba (1T) | — | 7.438 | — | 0.274 |
| Numba (parallel) | — | 71.131 | — | 3.292 |
| PyTorch (scatter) | — | 28.759 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.212 | 1.388 | 0.558 | 0.383 |
| Parakeet (par.parfor) | 0.193 | 1.308 | 0.341 | 0.312 |
| Parakeet (NumPy) | 0.462 | 7.006 | 1.918 | 1.913 |
| Parakeet (Biotite atoms to result) | 1.719 | — | 4.730 | — |
| PyTorch (torch.compile) | 0.079 | — | 1.321 | — |
| JAX (jit) | 0.255 | — | 0.312 | — |
| Parakeet (loop, 1T) | — | 10.961 | — | 0.330 |
| NumPy (broadcast) | — | 34.476 | — | 0.041 |
| Biotite (dihedral) | — | 43.382 | — | 0.044 |
| Numba (parallel) | — | 1.189 | — | 1.280 |
| PyTorch (vectorized) | — | 12.657 | — | 0.026 |
| Parakeet (Biotite backbone to result) | — | 7.701 | — | 4.697 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.684 | — | 0.393 | — |
| Parakeet (filter_pairs) | 2.008 | — | 0.320 | — |
| Parakeet (Biotite atoms to result) | 4.078 | 3.870 | 0.398 | 0.354 |
| PyTorch (cdist + nonzero) | 0.837 | — | 0.035 | — |
| Parakeet (cell list, multicore) | — | 1.761 | — | 0.833 |
| Parakeet (filtered comprehension) | — | 2.125 | — | 0.311 |
| Parakeet (par.filter_pairs) | — | 2.963 | — | 0.279 |
| Parakeet (loop, 1T) | — | 15.377 | — | 0.293 |
| SciPy (cKDTree.query_pairs) | — | 5.841 | — | 0.007 |
| Biotite (CellList) | — | 8.408 | — | 0.018 |
| Numba (parallel O(N^2)) | — | 5.430 | — | 1.534 |
| SciPy (cdist full matrix) | — | 113.117 | — | 0.112 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 112.908 | 193.036 | 0.623 | 0.631 |
| Parakeet (FASTQ text pairs to result) | 186.968 | 212.324 | 0.689 | 0.649 |
| Parakeet (read comprehension) | — | 200.186 | — | 0.794 |
| Parakeet (rolling loop, 1T) | — | 562.526 | — | 0.951 |
| Numba (parallel rolling) | — | 645.561 | — | 4.120 |
| Biotite (KmerAlphabet) | — | 5,755.028 | — | 11.822 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.042 | — | 0.725 | — |
| Parakeet (list[str] to result) | 7.670 | 5.101 | 0.239 | 0.216 |
| Parakeet (packed, multicore) | — | 1.491 | — | 0.964 |
| Parakeet (packed, 1T) | — | 9.969 | — | 0.552 |
| Numba (same unitig scoring, parallel) | — | 1.542 | — | 0.001 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 6.825 | — | 0.747 | — |
| Parakeet (list[str] to abundance) | 35.723 | 60.471 | 0.791 | 0.913 |
| Parakeet (rolling EC + EM, multicore) | — | 10.149 | — | 0.803 |
| Parakeet (k-mer + EM, multicore) | — | 151.181 | — | 0.734 |
| Parakeet (rolling EC + EM, 1T) | — | 93.403 | — | 0.830 |
| salmon quant (C++ CLI, multithreaded) | — | 792.660 | — | 0.796 |
| Numba (parallel EC + EM) | — | 76.630 | — | 5.184 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.005 | 1.769 |
| Parakeet (1T) | 25.697 | 0.028 |
| Numba (parallel, 32T) | 12.491 | 13.430 |
| isovar (openvax Python) | 16,170.184 | 16.239 |
| Python (pure reference) | 2,479.881 | 2.540 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic and indicator columns also have eager pandas references.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.210 | 1.883 | 0.600 | 0.602 |
| Parakeet (pandas, dense keys) | 1.840 | 3.708 | 0.536 | 0.985 |
| Parakeet (SeriesGroupBy .agg) | 1.843 | 4.303 | 0.391 | 0.730 |
| Parakeet (pandas, dynamic keys) | 11.465 | 88.125 | 0.841 | 1.027 |
| Parakeet (direct pd.DataFrame) | 13.044 | 94.350 | 0.018 | 0.102 |
| pandas (eager) | — | 24.931 | — | 0.034 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 33.219 | 67.819 | 0.814 | 0.875 |
| Parakeet (direct pd.DataFrame) | 37.763 | 85.036 | 0.039 | 0.086 |
| pandas (eager) | — | 23.847 | — | 0.033 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.765 | 20.458 | 0.707 | 1.027 |
| Parakeet (direct pd.DataFrame) | 10.010 | 26.870 | 0.012 | 0.032 |
| pandas (eager) | — | 9.004 | — | 0.022 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.266 | 3.925 | 0.292 | 0.430 |
| Parakeet (direct pd.DataFrame) | 4.015 | 11.823 | 0.007 | 0.009 |
| pandas (eager) | — | 5.066 | — | 0.016 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 7.814 | 3.336 | 0.308 | 0.584 |
| Parakeet (direct pd.Series) | 8.152 | 5.733 | 0.010 | 0.006 |
| pandas (eager) | — | 22.193 | — | 0.038 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.954 | 8.666 | 0.562 | 0.589 |
| Parakeet (direct pd.Series) | 15.686 | 11.459 | 0.014 | 0.015 |
| pandas (eager) | — | 28.530 | — | 0.038 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.183 | 1.962 | 0.320 | 0.637 |
| Parakeet (direct pd.Series Arrow) | 1.294 | 2.509 | 0.003 | 0.003 |
| pandas (eager, object str) | — | 18.061 | — | 0.023 |
| pandas (eager, pyarrow str) | — | 19.134 | — | 0.027 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.847 | 15.049 | 0.406 | 0.725 |
| Parakeet (direct pd.Series Float64) | 7.615 | 16.388 | 0.010 | 0.013 |
| pandas (eager) | — | 28.781 | — | 0.043 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.600 | 5.079 | 0.284 | 0.525 |
| Parakeet (direct pd.DataFrame) | 3.999 | 10.169 | 0.005 | 0.021 |
| pandas (eager) | — | 25.864 | — | 0.036 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 0.998 | 0.653 | 0.257 | 0.261 |
| Python class + NumPy (eager) | — | 1.478 | — | 0.003 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.378 | 2.774 | 0.181 | 0.224 |
| Parakeet (Alphabet LUT) | 1.441 | 1.311 | 0.175 | 0.209 |
| Parakeet (loop) | 1.032 | — | 0.182 | — |
| Parakeet (loop, 1T) | — | 0.718 | — | 0.240 |
| NumPy (broadcast) | — | 20.636 | — | 0.018 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.615 | 7.581 | 0.261 | 0.350 |
| pandas (eager) | — | 4.582 | — | 0.014 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.186 | 2.332 | 0.306 | 0.448 |
| pandas (eager) | — | 5.962 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.572 | 0.562 |
| Parakeet (comprehension) | 0.522 | 0.348 |
| Parakeet (par.* combinators) | 0.559 | 0.350 |
| Parakeet (par.map) | 0.487 | 0.341 |
| Parakeet (for loop) | 0.539 | 0.347 |
| Numba (parallel) | 0.280 | 1.046 |
| Faiss (IndexFlatL2) | 0.052 | 0.003 |
| SciPy (cKDTree) | 6.512 | 0.007 |
| scikit-learn (brute) | 1.012 | 0.020 |
| PyKeOps | 0.079 | 4.508 |
| PyTorch (cdist) | 0.367 | 0.014 |
| NumPy | 13.630 | 0.017 |
| JAX jit (blocked GEMM) | 0.537 | 0.196 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.256 | 0.417 |
| Parakeet (par.nn helpers) | 1.227 | 0.285 |
| Parakeet (comprehension) | 0.771 | 0.251 |
| Parakeet (par.* combinators) | 1.309 | 0.287 |
| Parakeet (for loop) | 3.386 | 0.278 |
| Numba (parallel) | 0.506 | 1.543 |
| PyKeOps | 0.172 | 4.345 |
| SciPy (cdist) | 1.260 | 0.008 |
| PyTorch (cdist) | 0.587 | 0.006 |
| NumPy | 15.026 | 0.015 |
| JAX jit (blocked GEMM) | 1.827 | 0.079 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.646 | 0.003 |
| Parakeet (comprehension) | 1.608 | 0.002 |
| Parakeet (par.* combinators) | 1.557 | 0.002 |
| Parakeet (par.map) | 1.555 | 0.002 |
| Parakeet (for loop) | 1.512 | 0.002 |
| Numba (parallel) | 3.931 | 0.004 |
| Faiss (IndexFlatL2) | 0.800 | 0.004 |
| SciPy (cKDTree) | 12.314 | 0.022 |
| scikit-learn (brute) | 17.040 | 0.018 |
| PyKeOps | 2.167 | 0.006 |
| PyTorch (cdist) | 1.239 | 0.019 |
| NumPy | 281.367 | 0.287 |
| JAX jit (blocked GEMM) | 4.397 | 0.078 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.458 | 0.005 |
| Parakeet (par.nn helpers) | 4.317 | 0.005 |
| Parakeet (comprehension) | 3.239 | 0.003 |
| Parakeet (par.* combinators) | 4.366 | 0.004 |
| Parakeet (for loop) | 18.840 | 0.016 |
| Numba (parallel) | 5.985 | 0.014 |
| PyKeOps | 4.137 | 0.007 |
| SciPy (cdist) | 92.428 | 0.086 |
| PyTorch (cdist) | 26.708 | 0.039 |
| NumPy | 345.518 | 0.327 |
| JAX jit (blocked GEMM) | 11.291 | 0.124 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.073 | 0.282 |
| Parakeet (par.nn helpers) | 2.037 | 0.280 |
| Parakeet (par.* combinators) | 10.256 | 0.934 |
| PyTorch SDPA | 0.351 | 0.004 |
| NumPy | 6.476 | 0.014 |
| JAX jit (causal SDPA) | 3.467 | 0.102 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.085 | 0.273 |
| Parakeet (par.nn helpers) | 2.173 | 0.267 |
| Parakeet (par.* combinators) | 29.835 | 0.255 |
| PyTorch (cross_entropy) | 0.366 | 0.004 |
| NumPy | 3.413 | 0.007 |
| JAX jit (blocked logsumexp) | 3.202 | 0.138 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.657 | 0.266 |
| Parakeet (comprehension) | 0.627 | 0.249 |
| Parakeet (NumPy broadcast) | 0.586 | 0.261 |
| Parakeet (for loop) | 0.652 | 0.242 |
| Numba (parallel) | 0.632 | 2.058 |
| Numba (serial) | 0.229 | 0.338 |
| PyTorch (scatter_add) | 0.419 | 0.001 |
| NumPy | 0.634 | 0.001 |
| JAX jit (segment sum) | 0.636 | 0.081 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.29.6 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`cee21106c36a`](https://github.com/iskandr/parakeet/commit/cee21106c36a0b7391131386697de84188586a39).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-AvMxggjV8ahAvOGn3aJtR4) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-pifOPxKKX56p8jqg8CaB9J) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-FKyfkX36pdL08L99fTvJPS) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-jSK5Sq77N6M6TQYJJ0slqN) · [local_containers](https://modal.com/apps/iskandr/main/ap-CREynx933tLP1YL5NsGjUd) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-RqkpvkNLTIom5JpOHJBs8D) · [index_networks](https://modal.com/apps/iskandr/main/ap-XYaur6543CiIfxfzEZlrrI) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-TayOP7vV8kGTSwbhfRsgA6) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-EuFFsUAV3sleEX543CDUNE) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-HbAAZrBDVtuOYwXLOimdSO) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-E0ceT4IXLmvpQVUssEfhdx) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-PbT2RSGGhaHKIBJEbS7q14) · [pandas](https://modal.com/apps/iskandr/main/ap-WF5rYlB6G6MtFxJinAfLa5) · [torch_interop](https://modal.com/apps/iskandr/main/ap-sKRVuUb3JY1f0F0Rixd9dG) · [nanogpt](https://modal.com/apps/iskandr/main/ap-G8efoc0ORmtZdeHaCt7kKv) · [trees](https://modal.com/apps/iskandr/main/ap-F7LCsznlc7LvAFO5csIXLi) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-4GfbdRGAHTHl2aHOYBlhkG)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-jgh5Og7SxYkDwRjOJIzFYQ) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-xzVG3raXFGjK9lJlGmGj16) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-KHtCTqwGvNk9VzmqOr4NHS) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-KhOehe7hfl2jJSyATY7YF8) · [local_containers](https://modal.com/apps/iskandr/main/ap-Lhm0cxGts6B7LpYJTh2Ymx) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-bhOb6WqWGPhyTjZKwjdSTD) · [index_networks](https://modal.com/apps/iskandr/main/ap-zNQitfwyHVcRYbnxx4Ahiu) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-PNJe2F4u9udLNiPnk8KVzm) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-RMDQ4B7AMBBtkgHQwpNM14) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-Hdk3Dtg5Qxbe3cqVCUgJqh) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-TEdLTJhX2QfInfJoudrSb7) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-i8fIy1fi5ixdUohHFknTUV) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-KAnwpkScAe55E6sPQGmXTA) · [torch_interop](https://modal.com/apps/iskandr/main/ap-kOR6hDnWflo7YtOw5i1Xwz) · [nanogpt](https://modal.com/apps/iskandr/main/ap-nm9MgucXNYwiZj3uZfW9yx) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-HfxB9WqpfgwEKcPTs80wCi)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.6/benchmarks)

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
| Parakeet (planned) | 0.228 | 0.990 | 0.821 | 0.662 |
| Parakeet (source order) | 213.921 | 31.999 | 1.198 | 0.310 |
| JAX jit (factored) | 0.207 | 0.826 | 0.223 | 0.417 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.196 | 0.787 | 0.505 | 0.242 |
| Parakeet (source order) | 0.731 | 0.530 | 0.400 | 0.199 |
| JAX jit (factored) | 0.256 | 0.284 | 0.195 | 0.082 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.159 | 0.605 | 0.503 | 0.232 |
| Parakeet (source order) | 0.984 | 1.036 | 0.466 | 0.216 |
| JAX jit (factored) | 0.185 | 0.517 | 0.133 | 0.076 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.311 | 1.221 | 0.697 | 0.204 |
| Parakeet (separate projections) | 0.351 | 1.178 | 0.704 | 0.009 |
| JAX jit (factored) | 0.332 | 3.348 | 3.643 | 0.082 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.354 | 2.468 | 0.678 | 0.589 |
| JAX jit (sorted segment reductions) | 0.502 | 4.942 | 0.346 | 0.514 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.992 | 2.466 | 0.423 | 0.227 |
| JAX jit (rolling hyperplane JVP) | 3.349 | 7.529 | 0.169 | 0.319 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.753 | 1.530 | 0.552 | 0.513 |
| JAX jit (rolling hyperplanes) | 3.866 | 4.234 | 0.293 | 0.370 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.004 | 1.970 | 0.487 | 0.703 |
| Parakeet (Arrow input) | 4.523 | 10.749 | 0.313 | 0.257 |
| pandas Categorical | — | 0.096 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.230 | 1.230 | 0.264 | 0.198 |
| JAX jit (static dictionary) | 0.306 | 0.403 | 0.118 | 0.127 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.412 | 1.477 | 0.463 | 0.518 |
| JAX jit (packed gather) | 0.313 | 0.809 | 0.194 | 0.149 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.405 | 14.415 | 0.003 | 0.574 |
| PyTorch eager | 0.222 | 2.126 | 0.001 | 0.002 |
| torch.compile | 0.233 | 0.663 | 0.998 | 2.688 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.471 | 338.149 | 12.959 | 21.218 |
| PyTorch eager | 3.529 | 24.738 | 0.005 | 0.084 |
| torch.compile | 1.603 | 17.921 | 7.088 | 7.906 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.640 | 1.653 | 1.395 | 0.628 |
| PyTorch eager | 0.047 | 0.327 | 0.104 | 0.051 |
| torch.compile | 0.057 | 1.372 | 3.667 | 19.112 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.645 | 3.643 | 2.201 | 0.920 |
| xarray with CuPy | 0.597 | — | 0.359 | — |
| xarray with NumPy | — | 4.056 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.114 | 3.148 | 0.685 | 1.266 |
| xarray with CuPy | 0.832 | — | 0.134 | — |
| xarray with NumPy | — | 9.840 | — | 0.032 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.321 | 2.251 | 0.419 | 0.335 |
| CuPy sparse | 0.483 | — | 8.439 | — |
| SciPy sparse | — | 7.190 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.497 | 1.693 | 0.438 | 0.375 |
| CuPy | 1.436 | — | 5.658 | — |
| Parakeet (Arrow batch to result) | 1.881 | 2.293 | 0.003 | 0.002 |
| NumPy | — | 0.523 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.866 | 17.609 | 2.050 | 0.878 |
| CuPy | 0.719 | — | 4.693 | — |
| NumPy | — | 3.746 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.801 | 1.017 | 1.292 | 0.960 |
| CuPy | 0.739 | — | 5.816 | — |
| NumPy | — | 5.516 | — | 0.006 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.381 | 1.289 | 0.900 | 0.624 |
| CuPy | 0.415 | — | 0.980 | — |
| NumPy | — | 0.737 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.264 | 0.903 | 1.275 | 0.458 |
| CuPy | 0.255 | — | 0.261 | — |
| NumPy | — | 0.476 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.412 | 1.854 | 0.802 | 0.721 |
| CuPy | 0.726 | — | 0.085 | — |
| NumPy | — | 1.351 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.249 | 0.700 | 0.294 | 0.273 |
| CuPy | 0.104 | — | 0.365 | — |
| NumPy | — | 0.358 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.283 | 0.199 | 0.203 | 0.198 |
| RDKit bulk (CPU) | 0.023 | 0.030 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.345 | 9.531 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 4.950 | 5.728 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.6/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.207 | 1.411 | 0.289 | 0.657 |
| CuPy | 0.250 | — | 4.057 | — |
| NumPy | — | 8.588 | — | 0.018 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.194 | 0.732 | 0.199 | 0.211 |
| CuPy | 0.154 | — | 0.154 | — |
| NumPy | — | 1.091 | — | 0.002 |

<!-- end measurements -->
