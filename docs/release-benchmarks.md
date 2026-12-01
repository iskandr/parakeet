# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.4 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.4) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.763 | 417.750 | 0.769 | 1.084 |
| Parakeet (comprehension) | 29.580 | 439.207 | 0.636 | 0.829 |
| Parakeet (par.* combinators) | 31.918 | 412.888 | 0.649 | 0.816 |
| Parakeet (par.map) | 29.872 | 433.414 | 0.268 | 0.821 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.335 | — | 0.280 | — |
| torch.compile | 18.183 | — | 7.330 | — |
| torch.compile (broadcast) | 75.368 | — | 7.067 | — |
| JAX jit | 130.548 | — | 0.415 | — |
| JAX jit (blocked GEMM) | 24.631 | 647.065 | 2.388 | 1.275 |
| Faiss (IndexFlatL2) | 16.744 | 1,129.354 | 0.115 | 1.199 |
| PyKeOps | 42.670 | 1,228.316 | 0.186 | 6.262 |
| Numba (parallel) | — | 1,648.763 | — | 2.793 |
| SciPy (cKDTree) | — | 2,625.786 | — | 2.955 |
| scikit-learn (brute) | — | 10,123.129 | — | 10.047 |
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
| Parakeet (NumPy style) · untiled | 7.802 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.175 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.819 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.192 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.372 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.370 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.428 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.444 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.407 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.727 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.588 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.551 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.285 | 1,881.181 | 2.035 | 2.364 |
| Parakeet (par.nn helpers) | 68.578 | 1,879.659 | 0.403 | 2.260 |
| Parakeet (comprehension) | 68.481 | 1,367.128 | 1.163 | 1.678 |
| Parakeet (par.* combinators) | 68.624 | 1,895.687 | 0.411 | 2.176 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 86.081 | — | 0.093 | — |
| torch.compile | 35.243 | — | 4.409 | — |
| torch.compile (broadcast) | 92.687 | — | 3.341 | — |
| JAX jit | 148.908 | — | 6.720 | — |
| JAX jit (blocked GEMM) | 49.108 | 5,834.273 | 1.843 | 6.605 |
| PyKeOps | 46.538 | 2,509.761 | 0.156 | 7.325 |
| Numba (parallel) | — | 2,369.803 | — | 4.210 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.663 | 2,941.674 | 2.597 | 3.136 |
| Parakeet (par.nn helpers) | 27.549 | 2,869.771 | 0.399 | 3.253 |
| Parakeet (par.* combinators) | 46.675 | 5,613.643 | 3.072 | 6.797 |
| CuPy | 122.950 | — | 5.354 | — |
| PyTorch SDPA | 13.121 | 196.601 | 0.080 | 0.219 |
| torch.compile | 13.433 | — | 0.139 | — |
| JAX jit | 22.891 | — | 3.944 | — |
| JAX jit (causal SDPA) | 22.660 | 1,943.127 | 0.650 | 2.050 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 17.020 | 20.149 | 0.523 | 0.388 |
| Parakeet (comprehension) | 15.078 | 25.295 | 0.481 | 0.318 |
| Parakeet (NumPy broadcast) | 13.526 | 25.565 | 0.329 | 0.311 |
| Parakeet (for loop) | 14.026 | 23.379 | 0.366 | 0.291 |
| CuPy | 26.398 | — | 0.988 | — |
| PyTorch (scatter_add) | 26.503 | 64.119 | 0.090 | 0.074 |
| torch.compile | 13.231 | — | 1.069 | — |
| JAX jit | 16.282 | — | 0.246 | — |
| JAX jit (segment sum) | 25.604 | 63.787 | 0.185 | 0.159 |
| Numba (parallel) | — | 25.029 | — | 2.674 |
| Numba (serial) | — | 41.644 | — | 0.791 |
| NumPy | — | 109.606 | — | 0.110 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 23.374 | 0.890 |
| Parakeet (pure BFS, multicore) | 11.045 | 0.980 |
| Parakeet (BFS->DFS, 1T) | 21.326 | 1.118 |
| Parakeet (BFS->DFS, multicore) | 11.379 | 1.151 |
| scikit-learn (HistGB) | 68.075 | 0.095 |
| LightGBM (1 tree) | 6.337 | 0.032 |
| XGBoost (hist, 1 tree) | 3.965 | 0.016 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.689 | 0.011 |
| Parakeet (pure BFS, multicore) | 6.799 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 9.048 | 0.009 |
| Parakeet (BFS->DFS, multicore) | 6.586 | 0.006 |
| scikit-learn (HistGB) | 56.116 | 0.059 |
| LightGBM (1 tree) | 8.547 | 0.028 |
| XGBoost (hist, 1 tree) | 3.613 | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.774 | 8,597.268 | 1.919 | 8.943 |
| Parakeet (par.nn helpers) | 37.781 | 8,849.107 | 0.279 | 9.190 |
| Parakeet (par.* combinators) | 86.868 | 172,199.833 | 1.725 | 178.849 |
| CuPy | 74.986 | — | 0.719 | — |
| PyTorch (cross_entropy) | 19.905 | 847.172 | 0.034 | 0.960 |
| torch.compile | 12.969 | — | 2.109 | — |
| JAX jit | 15.628 | — | 5.217 | — |
| JAX jit (blocked logsumexp) | 21.885 | 1,995.666 | 1.555 | 2.376 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 0.991 | 1.693 | 0.009 / 0.275 | 96 → 87 | 6.74e-05 |
| Medium | 4.249 | 5.257 | 0.025 / 0.398 | 178 → 149 | 6.66e-05 |
| Large | 16.451 | 17.360 | 2.681 / 0.606 | 307 → 193 | 5.58e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.576 | 29.115 | 0.478 | 0.154 | 0 | 0 | — |
| Parakeet functional FP32 | 4.761 | 35.873 | 10.697 | 9.115 | 9.9e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.079 | — | 15.362 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 8.432 | — | 5.888 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 1.076 | — | 9.739 | — | 7e-05 | — | 89 |
| Parakeet tuned TF32 | 0.991 | — | 6.676 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.057 | — | 14.464 | — | 7.6e-05 | — | 106 |
| torch.compile FP32 | 2.493 | 13.383 | 10.941 | 23.278 | 5.9e-08 | 1e-07 | — |
| torch.compile TF32 | 2.472 | — | 3.959 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 2.588 | — | 7.126 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.725 | 31.962 | 31.430 | 1.624 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.045 | — | 11.141 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.179 | 30.373 | 7.973 | 0.757 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.693 | — | 4.345 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 42.529 | — | 9.785 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.936 | 148.508 | 0.027 | 0.567 | 0 | 0 | — |
| Parakeet functional FP32 | 23.435 | 291.218 | 17.141 | 24.186 | 2.1e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.429 | — | 14.235 | — | 7.9e-05 | — | 161 |
| Parakeet packed TF32 | 48.048 | — | 9.784 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.708 | — | 24.588 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.249 | — | 16.244 | — | 7.8e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.251 | — | 20.477 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.824 | 127.773 | 8.441 | 11.727 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.960 | — | 6.514 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.087 | — | 7.449 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.648 | 246.885 | 42.193 | 1.266 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.901 | — | 15.315 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.296 | 272.624 | 12.762 | 1.120 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.257 | — | 6.086 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 307.766 | — | 26.488 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.784 | 845.799 | 0.092 | 1.710 | 0 | 0 | — |
| Parakeet functional FP32 | 102.098 | 1,577.134 | 36.068 | 47.585 | 2.4e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 25.586 | — | 30.351 | — | 8.2e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.152 | — | 17.483 | — | 8.1e-05 (4 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.671 | — | 48.905 | — | 7.7e-05 (4 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 16.451 | — | 31.396 | — | 8.1e-05 (6 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 27.139 | — | 40.735 | — | 8.1e-05 (5 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.132 | 655.078 | 12.658 | 15.868 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.343 | — | 9.164 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.787 | — | 8.102 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.422 | 1,054.593 | 41.839 | 2.376 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.871 | — | 16.533 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 42.954 | 1,053.906 | 13.772 | 2.353 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.360 | — | 7.249 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,634.237 | — | 54.435 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.4/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 12.652 | 0.515 |
| Parakeet TF32 PTX | 8.228 | 26.992 |
| Parakeet TF32 NVRTC | 7.329 | 24.391 |
| Parakeet TF32 nvcc | 7.414 | 24.487 |
| torch.compile FP32 | 8.276 | 10.769 |
| torch.compile TF32 | 3.912 | 6.320 |
| torch.compile SDPA TF32 | 4.036 | 6.623 |
| JAX jit FP32 | 11.086 | 41.592 |
| JAX jit TF32 | 5.902 | 15.171 |
| JAX tuned (QKV + SDPA) FP32 | 10.137 | 12.903 |
| JAX tuned (QKV + SDPA) TF32 | 5.246 | 6.037 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 35.073 | 1,476.996 | 0.490 | 3.051 |
| Parakeet (2D comprehension) | 24.855 | 1,345.633 | 0.333 | 1.572 |
| PyTorch (CUDA eager) | 301.835 | — | 0.399 | — |
| PyTorch (CUDA torch.compile) | 19.759 | — | 97.887 | — |
| JAX (CUDA jit) | 27.863 | — | 6.128 | — |
| Numba (parallel) | — | 977.405 | — | 1.804 |
| PyTorch (shifted stencil) | — | 16,203.064 | — | 16.016 |
| JAX (jit shifted stencil) | — | 1,906.723 | — | 2.864 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 49.025 | 780.437 | 1.910 | 1.274 |
| Parakeet (online parfor, O(N) mem) | 1,169.591 | 1,271.434 | 1.481 | 1.524 |
| PyTorch (CUDA eager) | 46.436 | — | 0.326 | — |
| PyTorch (CUDA torch.compile) | 16.544 | — | 26.132 | — |
| JAX (CUDA jit) | 12.440 | — | 3.554 | — |
| SciPy (cdist + logsumexp) | — | 21,781.468 | — | 22.021 |
| Numba (parallel online) | — | 1,183.947 | — | 3.257 |
| PyTorch (cdist + logsumexp) | — | 2,995.078 | — | 3.121 |
| JAX (jit + logsumexp) | — | 1,219.985 | — | 1.289 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 10.858 | 603.196 | 0.288 | 0.798 |
| Parakeet (NumPy vectorized) | 11.026 | 603.539 | 0.501 | 1.008 |
| PyTorch (CUDA eager) | 877.184 | — | 0.881 | — |
| JAX (CUDA jit) | 34.737 | — | 0.180 | — |
| NumPy (vectorized RK4) | — | 46,513.917 | — | 43.683 |
| Numba (parallel) | — | 587.766 | — | 1.112 |
| PyTorch (vectorized RK4) | — | 9,717.293 | — | 9.634 |
| JAX (jit + fori_loop) | — | 4,971.065 | — | 5.008 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,777.063 | 818.684 | 1.867 | 1.110 |
| Parakeet (par.value_and_grad) | 76.968 | 2,372.017 | 0.847 | 2.966 |
| Parakeet (closed-form grad) | 74.441 | 2,555.592 | 0.784 | 2.705 |
| PyTorch (CUDA autograd) | 35.218 | — | 0.141 | — |
| JAX (CUDA jit + value_and_grad) | 31.435 | — | 0.426 | — |
| NumPy (vectorized GD) | — | 2,614.156 | — | 2.756 |
| Numba (parallel) | — | 911.878 | — | 2.127 |
| PyTorch (autograd GD) | — | 5,408.863 | — | 5.192 |
| JAX (jit + value_and_grad) | — | 4,617.421 | — | 4.606 |
| scikit-learn (L-BFGS solver) | — | 601.066 | — | 0.602 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.393 | 23.360 | 0.334 | 0.602 |
| JAX (sorted segment sum) | 6.687 | — | 0.161 | — |
| Parakeet (comprehension) | — | 24.208 | — | 0.300 |
| Parakeet (loop, 1T) | — | 26.710 | — | 0.319 |
| SciPy (scipy.sparse CSR) | — | 54.006 | — | 0.061 |
| Numba (parallel) | — | 40.417 | — | 1.170 |
| PyTorch (sparse CSR mm) | — | 20.331 | — | 0.049 |
| JAX (jit segment_sum) | — | 192.377 | — | 0.407 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.462 | 2.021 | 0.356 | 0.427 |
| JAX (batched anti-diagonals) | 4.156 | — | 0.143 | — |
| Parakeet (loop, 1T) | — | 26.787 | — | 0.242 |
| Numba (parallel) | — | 2.550 | — | 0.911 |
| NumPy (anti-diagonal batched) | — | 986.772 | — | 1.042 |
| PyTorch (anti-diagonal batched) | — | 167.020 | — | 0.163 |
| JAX (vmap + lax.scan) | — | 54.119 | — | 0.381 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 4.859 | 2.667 | 0.410 | 0.280 |
| JAX (jit + lax.scan) | 3.179 | 36.446 | 0.137 | 0.232 |
| NumPy (batched vectorized) | — | 355.427 | — | 0.364 |
| Numba (parallel) | — | 2.927 | — | 1.486 |
| PyTorch (batched vectorized) | — | 70.842 | — | 0.078 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.305 | 7.012 | 0.372 | 3.406 |
| Parakeet (par.map) | 0.310 | — | 0.284 | — |
| Parakeet (comprehension) | 0.296 | 6.715 | 0.265 | 0.210 |
| PyTorch (torch.compile) | 0.142 | — | 2.862 | — |
| PyTorch (eager) | 0.658 | — | 0.077 | — |
| JAX (jit) | 0.379 | — | 0.188 | — |
| Parakeet (par operators) | — | 6.542 | — | 0.218 |
| Parakeet (loop, 1T) | — | 6.968 | — | 0.307 |
| NumPy (broadcast) | — | 215.519 | — | 0.218 |
| Numba (parallel) | — | 3.911 | — | 1.263 |
| Numba (1T) | — | 98.112 | — | 0.359 |
| PyTorch (CPU) | — | 28.899 | — | 0.093 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.228 | — | 0.284 | — |
| Parakeet (comprehension) | 0.227 | 3.648 | 0.296 | 0.228 |
| JAX (jit) | 4.249 | — | 0.125 | — |
| Parakeet (par operators) | — | 3.565 | — | 0.223 |
| Parakeet (loop, 1T) | — | 86.876 | — | 0.469 |
| NumPy (vectorized) | — | 1,346.633 | — | 1.398 |
| Numba (parallel) | — | 6.574 | — | 0.468 |
| Numba (1T) | — | 80.454 | — | 0.285 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.135 | — | 0.248 | — |
| Parakeet (NumPy) | 2.364 | 8.081 | 1.807 | 0.549 |
| Parakeet (comprehension) | 8.604 | 4.623 | 1.821 | 0.277 |
| PyTorch (torch.compile) | 0.414 | — | 1.352 | — |
| JAX (jit) | 0.455 | — | 1.359 | — |
| Parakeet (par operators) | — | 2.903 | — | 0.207 |
| Parakeet (loop, 1T) | — | 59.096 | — | 0.297 |
| NumPy (broadcast) | — | 865.843 | — | 0.864 |
| Numba (parallel) | — | 3.707 | — | 0.480 |
| PyTorch (broadcast) | — | 70.954 | — | 0.070 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.979 | 17.793 | 0.513 | 0.419 |
| Parakeet (par.parfor) | 24.236 | — | 0.327 | — |
| Parakeet (comprehension) | 0.788 | 17.654 | 0.347 | 0.347 |
| PyTorch (torch.compile) | 0.288 | — | 4.331 | — |
| JAX (jit) | 2.199 | — | 0.076 | — |
| Parakeet (par operators) | — | 9.966 | — | 0.307 |
| Parakeet (loop, 1T) | — | 65.528 | — | 0.339 |
| NumPy (slicing) | — | 34.221 | — | 0.041 |
| Numba (parallel) | — | 8.538 | — | 0.490 |
| PyTorch (conv2d) | — | 68.644 | — | 0.294 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.400 | — | 0.284 | — |
| JAX (associative_scan) | 0.896 | — | 1.478 | — |
| Parakeet (parallel scan) | — | 5.213 | — | 0.217 |
| Parakeet (SciPy lfilter) | — | 4.583 | — | 0.230 |
| Parakeet (1T) | — | 37.989 | — | 0.226 |
| SciPy (lfilter) | — | 52.736 | — | 0.057 |
| Numba (1T) | — | 18.610 | — | 0.152 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.163 | 17.739 | 0.812 | 0.534 |
| Parakeet (comprehension) | 4.154 | 18.404 | 0.679 | 0.533 |
| PyTorch (torch.compile) | 0.469 | — | 1.946 | — |
| JAX (jit) | 0.981 | — | 0.435 | — |
| Parakeet (loop, 1T) | — | 297.856 | — | 0.829 |
| NumPy (matmul + add.at) | — | 155.186 | — | 0.157 |
| Numba (parallel) | — | 14.407 | — | 2.190 |
| PyTorch (cdist + scatter) | — | 21.276 | — | 0.086 |
| scikit-learn (KMeans, 1 iter) | — | 68.004 | — | 0.123 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.4/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 9.805 | — | 0.488 | — |
| Parakeet (Biotite sequences to score) | 26.901 | 4.562 | 0.655 | 0.527 |
| Parakeet (score-only, multicore) | — | 1.183 | — | 0.355 |
| Parakeet (traceback, multicore) | — | 1.542 | — | 0.569 |
| Parakeet (traceback, 1T) | — | 13.716 | — | 0.541 |
| Biopython (C PairwiseAligner) | — | 14.517 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 22.757 | — | 0.025 |
| parasail (C SIMD) | — | 12.094 | — | 0.012 |
| Numba (parallel) | — | 1.540 | — | 1.251 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.760 | — | 0.606 | — |
| Parakeet (list[str] to result) | 50.951 | 1.978 | 0.559 | 0.268 |
| Parakeet (pandas Arrow strings to result) | 177.233 | 1.702 | 0.487 | 0.259 |
| Parakeet (Myers, multicore) | — | 0.929 | — | 0.596 |
| Parakeet (Myers, 1T) | — | 4.311 | — | 0.218 |
| Parakeet (naive DP, multicore) | — | 4.372 | — | 0.252 |
| edlib (C++ Myers) | — | 6.935 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 4.788 | — | 0.005 |
| Numba (parallel) | — | 0.914 | — | 2.295 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.697 | — | 1.478 | — |
| PyTorch (torch.compile float32) | 0.761 | — | 2.840 | — |
| Parakeet (tiled, multicore) | — | 24.460 | — | 2.776 |
| Parakeet (tiled, 1T) | — | 53.725 | — | 0.429 |
| Parakeet (naive loop, 1T) | — | 67.382 | — | 0.247 |
| RDKit (C++ BulkTanimoto) | — | 291.599 | — | 0.289 |
| Numba (parallel) | — | 3.410 | — | 0.783 |
| SciPy (cdist jaccard) | — | 7,491.482 | — | 7.426 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.080 | — | 4.011 | — |
| Parakeet (comprehension) | 1.179 | — | 3.976 | — |
| Parakeet (Biotite atoms to result) | 1.995 | — | 4.352 | — |
| PyTorch (batched SVD) | 1.808 | 7.682 | 0.817 | 0.038 |
| Parakeet (par.map, multicore) | — | 1.653 | — | 3.281 |
| Parakeet (comprehension, multicore) | — | 1.806 | — | 3.331 |
| Parakeet (naive loop, 1T) | — | 14.927 | — | 1.864 |
| NumPy (batched SVD) | — | 26.111 | — | 0.026 |
| Biotite (batched f32) | — | 26.584 | — | 0.026 |
| Parakeet (Biotite structures to result) | — | 2.766 | — | 3.026 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.476 | — | 0.319 | — |
| PyTorch (scatter_add) | 0.895 | — | 0.053 | — |
| Parakeet (scatter, multicore) | — | 25.608 | — | 0.342 |
| Parakeet (scatter, 1T) | — | 24.623 | — | 0.237 |
| Parakeet (naive loop, 1T) | — | 21.586 | — | 0.239 |
| NumPy (6× bincount) | — | 53.237 | — | 0.058 |
| Numba (1T) | — | 10.455 | — | 0.285 |
| Numba (parallel) | — | 54.999 | — | 3.234 |
| PyTorch (scatter) | — | 32.680 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.277 | 1.643 | 0.652 | 0.374 |
| Parakeet (par.parfor) | 0.266 | 1.496 | 0.411 | 0.306 |
| Parakeet (NumPy) | 0.493 | 9.425 | 2.265 | 2.004 |
| Parakeet (Biotite atoms to result) | 1.734 | — | 6.140 | — |
| PyTorch (torch.compile) | 0.100 | — | 1.839 | — |
| JAX (jit) | 0.356 | — | 0.409 | — |
| Parakeet (loop, 1T) | — | 10.332 | — | 0.307 |
| NumPy (broadcast) | — | 44.640 | — | 0.046 |
| Biotite (dihedral) | — | 47.123 | — | 0.047 |
| Numba (parallel) | — | 1.419 | — | 1.442 |
| PyTorch (vectorized) | — | 15.944 | — | 0.045 |
| Parakeet (Biotite backbone to result) | — | 8.948 | — | 6.259 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.708 | — | 0.447 | — |
| Parakeet (filter_pairs) | 2.027 | — | 0.384 | — |
| Parakeet (Biotite atoms to result) | 3.990 | 4.533 | 0.445 | 0.343 |
| PyTorch (cdist + nonzero) | 0.894 | — | 0.059 | — |
| Parakeet (cell list, multicore) | — | 1.806 | — | 0.804 |
| Parakeet (filtered comprehension) | — | 2.671 | — | 0.298 |
| Parakeet (par.filter_pairs) | — | 3.389 | — | 0.282 |
| Parakeet (loop, 1T) | — | 14.580 | — | 0.273 |
| SciPy (cKDTree.query_pairs) | — | 5.441 | — | 0.007 |
| Biotite (CellList) | — | 9.239 | — | 0.015 |
| Numba (parallel O(N^2)) | — | 4.950 | — | 1.775 |
| SciPy (cdist full matrix) | — | 113.177 | — | 0.117 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 129.372 | 158.669 | 0.725 | 0.604 |
| Parakeet (FASTQ text pairs to result) | 192.766 | 160.378 | 0.787 | 0.579 |
| Parakeet (read comprehension) | — | 164.716 | — | 0.675 |
| Parakeet (rolling loop, 1T) | — | 302.034 | — | 0.678 |
| Numba (parallel rolling) | — | 510.332 | — | 3.943 |
| Biotite (KmerAlphabet) | — | 7,842.547 | — | 9.587 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.964 | — | 0.851 | — |
| Parakeet (list[str] to result) | 7.325 | 6.793 | 0.274 | 0.212 |
| Parakeet (packed, multicore) | — | 2.006 | — | 1.050 |
| Parakeet (packed, 1T) | — | 9.542 | — | 0.550 |
| Numba (same unitig scoring, parallel) | — | 1.660 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 8.191 | — | 0.881 | — |
| Parakeet (list[str] to abundance) | 52.544 | 60.376 | 0.926 | 0.839 |
| Parakeet (rolling EC + EM, multicore) | — | 10.759 | — | 0.755 |
| Parakeet (k-mer + EM, multicore) | — | 141.917 | — | 0.692 |
| Parakeet (rolling EC + EM, 1T) | — | 73.278 | — | 0.692 |
| salmon quant (C++ CLI, multithreaded) | — | 1,029.124 | — | 1.027 |
| Numba (parallel EC + EM) | — | 74.226 | — | 5.030 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.327 | 1.712 |
| Parakeet (1T) | 26.358 | 0.028 |
| Numba (parallel, 32T) | 12.443 | 12.612 |
| isovar (openvax Python) | 15,123.030 | 14.992 |
| Python (pure reference) | 2,389.525 | 2.337 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic and indicator columns also have eager pandas references.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.379 | 2.167 | 0.722 | 0.559 |
| Parakeet (pandas, dense keys) | 2.127 | 4.041 | 0.598 | 0.993 |
| Parakeet (SeriesGroupBy .agg) | 2.154 | 3.807 | 0.440 | 0.736 |
| Parakeet (pandas, dynamic keys) | 17.376 | 51.381 | 0.908 | 0.868 |
| Parakeet (direct pd.DataFrame) | 22.108 | 58.734 | 0.021 | 0.070 |
| pandas (eager) | — | 21.103 | — | 0.029 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 59.888 | 45.018 | 0.913 | 0.757 |
| Parakeet (direct pd.DataFrame) | 59.727 | 66.304 | 0.064 | 0.048 |
| pandas (eager) | — | 19.042 | — | 0.026 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 13.220 | 16.603 | 0.801 | 1.022 |
| Parakeet (direct pd.DataFrame) | 18.254 | 21.351 | 0.019 | 0.032 |
| pandas (eager) | — | 10.588 | — | 0.016 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.478 | 3.094 | 0.331 | 0.389 |
| Parakeet (direct pd.DataFrame) | 4.336 | 7.268 | 0.008 | 0.008 |
| pandas (eager) | — | 5.249 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 8.039 | 11.150 | 0.359 | 0.624 |
| Parakeet (direct pd.Series) | 9.201 | 12.639 | 0.011 | 0.013 |
| pandas (eager) | — | 30.957 | — | 0.036 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.489 | 24.600 | 0.630 | 0.571 |
| Parakeet (direct pd.Series) | 16.439 | 22.693 | 0.016 | 0.024 |
| pandas (eager) | — | 35.622 | — | 0.035 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.242 | 2.062 | 0.346 | 0.556 |
| Parakeet (direct pd.Series Arrow) | 1.419 | 2.228 | 0.003 | 0.003 |
| pandas (eager, object str) | — | 18.108 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 18.326 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 10.403 | 12.758 | 0.448 | 0.615 |
| Parakeet (direct pd.Series Float64) | 11.227 | 14.002 | 0.014 | 0.017 |
| pandas (eager) | — | 25.416 | — | 0.034 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.933 | 4.498 | 0.330 | 0.407 |
| Parakeet (direct pd.DataFrame) | 5.154 | 8.586 | 0.007 | 0.010 |
| pandas (eager) | — | 25.807 | — | 0.030 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.046 | 0.542 | 0.304 | 0.219 |
| Python class + NumPy (eager) | — | 3.892 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.612 | 2.391 | 0.202 | 0.176 |
| Parakeet (Alphabet LUT) | 1.670 | 1.096 | 0.195 | 0.176 |
| Parakeet (loop) | 1.200 | — | 0.203 | — |
| Parakeet (loop, 1T) | — | 0.687 | — | 0.210 |
| NumPy (broadcast) | — | 17.997 | — | 0.018 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 4.204 | 5.633 | 0.293 | 0.313 |
| pandas (eager) | — | 7.690 | — | 0.013 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.208 | 2.375 | 0.328 | 0.415 |
| pandas (eager) | — | 3.758 | — | 0.007 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.532 | 0.636 |
| Parakeet (comprehension) | 0.532 | 0.394 |
| Parakeet (par.* combinators) | 0.606 | 0.398 |
| Parakeet (par.map) | 0.600 | 0.394 |
| Parakeet (for loop) | 0.586 | 0.398 |
| Numba (parallel) | 0.404 | 1.129 |
| Faiss (IndexFlatL2) | 0.082 | 0.004 |
| SciPy (cKDTree) | 9.160 | 0.010 |
| scikit-learn (brute) | 1.208 | 0.022 |
| PyKeOps | 0.108 | 5.264 |
| PyTorch (cdist) | 0.406 | 0.017 |
| NumPy | 15.844 | 0.019 |
| JAX jit (blocked GEMM) | 0.567 | 0.239 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.298 | 0.459 |
| Parakeet (par.nn helpers) | 1.340 | 0.331 |
| Parakeet (comprehension) | 0.863 | 0.291 |
| Parakeet (par.* combinators) | 1.382 | 0.325 |
| Parakeet (for loop) | 3.593 | 0.325 |
| Numba (parallel) | 0.748 | 1.889 |
| PyKeOps | 0.215 | 5.049 |
| SciPy (cdist) | 1.501 | 0.008 |
| PyTorch (cdist) | 0.748 | 0.007 |
| NumPy | 17.110 | 0.018 |
| JAX jit (blocked GEMM) | 2.660 | 0.102 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.609 | 0.003 |
| Parakeet (comprehension) | 1.661 | 0.002 |
| Parakeet (par.* combinators) | 1.652 | 0.002 |
| Parakeet (par.map) | 1.647 | 0.002 |
| Parakeet (for loop) | 1.588 | 0.002 |
| Numba (parallel) | 4.467 | 0.004 |
| Faiss (IndexFlatL2) | 1.216 | 0.002 |
| SciPy (cKDTree) | 14.004 | 0.021 |
| scikit-learn (brute) | 18.489 | 0.020 |
| PyKeOps | 2.157 | 0.005 |
| PyTorch (cdist) | 1.739 | 0.018 |
| NumPy | 323.884 | 0.320 |
| JAX jit (blocked GEMM) | 5.827 | 0.110 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.653 | 0.005 |
| Parakeet (par.nn helpers) | 4.511 | 0.005 |
| Parakeet (comprehension) | 3.485 | 0.004 |
| Parakeet (par.* combinators) | 4.484 | 0.004 |
| Parakeet (for loop) | 21.660 | 0.021 |
| Numba (parallel) | 5.980 | 0.007 |
| PyKeOps | 4.642 | 0.015 |
| SciPy (cdist) | 89.342 | 0.086 |
| PyTorch (cdist) | 25.270 | 0.130 |
| NumPy | 365.938 | 0.365 |
| JAX jit (blocked GEMM) | 12.517 | 0.116 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.307 | 0.310 |
| Parakeet (par.nn helpers) | 2.314 | 0.328 |
| Parakeet (par.* combinators) | 11.294 | 1.021 |
| PyTorch SDPA | 0.497 | 0.004 |
| NumPy | 7.069 | 0.015 |
| JAX jit (causal SDPA) | 3.653 | 0.101 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.040 | 0.303 |
| Parakeet (par.nn helpers) | 2.036 | 0.302 |
| Parakeet (par.* combinators) | 30.636 | 0.273 |
| PyTorch (cross_entropy) | 0.412 | 0.004 |
| NumPy | 3.385 | 0.009 |
| JAX jit (blocked logsumexp) | 3.960 | 0.170 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.803 | 0.292 |
| Parakeet (comprehension) | 0.771 | 0.289 |
| Parakeet (NumPy broadcast) | 0.686 | 0.284 |
| Parakeet (for loop) | 0.762 | 0.280 |
| Numba (parallel) | 0.718 | 2.580 |
| Numba (serial) | 0.269 | 0.373 |
| PyTorch (scatter_add) | 0.467 | 0.001 |
| NumPy | 0.721 | 0.001 |
| JAX jit (segment sum) | 1.089 | 0.104 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.29.4 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`74d68e257a95`](https://github.com/iskandr/parakeet/commit/74d68e257a95229324dec8b97b85404c987b4e69).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-SgPg10MICct0dEpJYdo5UJ) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-15UMzGJqOA2GEltuCM8CSa) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-lznoUuZOmoQZIaNmZKifGF) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-YwuQwvHVCRqekpS9bObgAr) · [local_containers](https://modal.com/apps/iskandr/main/ap-sPTti8HQh32i7Hd003hFTJ) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-QvoVZzToV1dbTOlocG4f4s) · [index_networks](https://modal.com/apps/iskandr/main/ap-BNB1ulJDlUS1vZLMM6AG9C) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-TZeRHo4FuxdC3pqcd7PtKA) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-89UM5L0GPNZaK53POmRB8W) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-4ifY196flzcDq8lu9i41OL) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-YmhlNkO3cCZ5l68MiyzW1N) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-8PMgDvAsHjQnZ3cgvRc0sW) · [pandas](https://modal.com/apps/iskandr/main/ap-xZldaOqCb1Ir5ZVRp8humn) · [torch_interop](https://modal.com/apps/iskandr/main/ap-aLVcsysEQQO5IVORHbejw4) · [nanogpt](https://modal.com/apps/iskandr/main/ap-1rsKkgR9ENdyhceY6vngCJ) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-dFTgUVJIPGEN8jH7VN9ZG2)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-WKgtci1y2f8Olpgb3YvdIK) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-xpIAXQIq2mPSsYkc2Estb5) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-NteYU1G2uISjRgfGh9ncVe) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-4NEj5cIvLvOTcRgrRTyNvD) · [local_containers](https://modal.com/apps/iskandr/main/ap-FKDmGyTWNCJv1NVsBMmGE5) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-U9MdPrLyX56lk77CZbYANq) · [index_networks](https://modal.com/apps/iskandr/main/ap-R1NrXAaVjJHxpSx0bZQ68p) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-KoxuO5jGid19JuqBK82eCx) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-OQRwoBvqflOioPhgmn4i4S) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-ee8E18Mp9n6Ud60i0RhHIE) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-BXzgwACcpSpmMObOZWLX5K) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-IUwQNKAwZgiJDCijseHwOy) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-7hjdplE2QHw12kdABeYmrq) · [torch_interop](https://modal.com/apps/iskandr/main/ap-nzXnBY5LRvRcaPpoWRnqdb) · [nanogpt](https://modal.com/apps/iskandr/main/ap-fm9ewB78g7CfpZGqgXUQW5) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-FPHgucWNTktxSNLhJATUnv)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.4/benchmarks)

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
| Parakeet (planned) | 0.226 | 0.692 | 0.811 | 0.534 |
| Parakeet (source order) | 213.880 | 6.415 | 1.171 | 0.232 |
| JAX jit (factored) | 0.271 | 0.671 | 0.239 | 0.275 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.218 | 0.706 | 0.545 | 0.205 |
| Parakeet (source order) | 0.755 | 0.494 | 0.434 | 0.188 |
| JAX jit (factored) | 0.268 | 0.182 | 0.194 | 0.098 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.171 | 0.712 | 0.537 | 0.230 |
| Parakeet (source order) | 1.004 | 1.077 | 0.499 | 0.212 |
| JAX jit (factored) | 0.228 | 0.509 | 0.169 | 0.073 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.317 | 1.256 | 0.703 | 0.236 |
| Parakeet (separate projections) | 0.367 | 1.332 | 0.638 | 0.009 |
| JAX jit (factored) | 0.474 | 3.381 | 3.916 | 0.077 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.376 | 3.320 | 0.685 | 0.641 |
| JAX jit (sorted segment reductions) | 0.549 | 4.978 | 0.383 | 0.467 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.678 | 1.308 | 0.395 | 0.487 |
| JAX jit (rolling hyperplanes) | 2.819 | 3.392 | 0.184 | 0.354 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.887 | 1.897 | 0.419 | 0.521 |
| Parakeet (Arrow input) | 4.096 | 5.181 | 0.287 | 0.216 |
| pandas Categorical | — | 0.050 | — | 0.001 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.228 | 1.418 | 0.230 | 0.173 |
| JAX jit (static dictionary) | 0.293 | 0.481 | 0.104 | 0.101 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.291 | 1.010 | 0.373 | 0.377 |
| JAX jit (packed gather) | 0.304 | 0.684 | 0.145 | 0.118 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.430 | 15.839 | 0.004 | 0.597 |
| PyTorch eager | 0.233 | 1.047 | 0.001 | 0.005 |
| torch.compile | 0.231 | 3.200 | 1.081 | 2.725 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.364 | 237.286 | 12.690 | 19.448 |
| PyTorch eager | 3.364 | 37.036 | 0.005 | 0.050 |
| torch.compile | 1.581 | 17.204 | 7.074 | 7.196 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.657 | 1.519 | 1.491 | 0.565 |
| PyTorch eager | 0.046 | 0.306 | 0.114 | 0.029 |
| torch.compile | 0.060 | 0.232 | 3.653 | 20.148 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.455 | 2.406 | 1.799 | 0.770 |
| xarray with CuPy | 0.402 | — | 0.286 | — |
| xarray with NumPy | — | 3.454 | — | 0.008 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.915 | 2.367 | 0.535 | 1.182 |
| xarray with CuPy | 0.649 | — | 0.105 | — |
| xarray with NumPy | — | 9.611 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.380 | 2.639 | 0.482 | 0.416 |
| CuPy sparse | 0.565 | — | 10.287 | — |
| SciPy sparse | — | 6.633 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.592 | 2.394 | 0.489 | 0.383 |
| CuPy | 1.618 | — | 6.453 | — |
| Parakeet (Arrow batch to result) | 2.111 | 3.548 | 0.003 | 0.006 |
| NumPy | — | 0.698 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 4.803 | 17.642 | 2.114 | 0.843 |
| CuPy | 0.803 | — | 5.444 | — |
| NumPy | — | 3.740 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.975 | 0.945 | 1.413 | 0.985 |
| CuPy | 0.874 | — | 6.306 | — |
| NumPy | — | 5.722 | — | 0.006 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.427 | 1.240 | 0.945 | 0.632 |
| CuPy | 0.493 | — | 1.093 | — |
| NumPy | — | 0.741 | — | 0.002 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.303 | 0.828 | 1.492 | 0.461 |
| CuPy | 0.302 | — | 0.293 | — |
| NumPy | — | 0.480 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.469 | 1.752 | 0.831 | 0.723 |
| CuPy | 0.851 | — | 0.101 | — |
| NumPy | — | 1.328 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.287 | 0.697 | 0.335 | 0.265 |
| CuPy | 0.127 | — | 0.384 | — |
| NumPy | — | 0.347 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.308 | 0.189 | 0.226 | 0.183 |
| RDKit bulk (CPU) | 0.025 | 0.028 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.744 | 9.312 | 0.009 | 0.010 |
| RDKit parse and bulk (CPU) | 5.025 | 5.612 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular event histories and packed tokens

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks every output. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.29.4/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.263 | 0.573 | 0.377 | 0.498 |
| CuPy | 0.425 | — | 5.335 | — |
| NumPy | — | 4.909 | — | 0.006 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.270 | 0.437 | 0.244 | 0.192 |
| CuPy | 0.270 | — | 0.186 | — |
| NumPy | — | 0.944 | — | 0.002 |

<!-- end measurements -->
