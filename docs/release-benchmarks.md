# Release benchmarks

<a id="overview"></a>

Parakeet v1.29.0 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.29.0) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.579 | 413.822 | 0.662 | 1.101 |
| Parakeet (comprehension) | 29.582 | 436.316 | 0.578 | 0.851 |
| Parakeet (par.* combinators) | 31.574 | 413.709 | 0.580 | 0.813 |
| Parakeet (par.map) | 29.580 | 435.423 | 0.235 | 0.829 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.289 | — | 0.216 | — |
| torch.compile | 19.448 | — | 5.298 | — |
| torch.compile (broadcast) | 80.379 | — | 6.828 | — |
| JAX jit | 130.079 | — | 0.306 | — |
| JAX jit (blocked GEMM) | 24.776 | 735.781 | 1.862 | 1.079 |
| Faiss (IndexFlatL2) | 17.823 | 1,703.938 | 0.087 | 1.740 |
| PyKeOps | 42.693 | 1,315.514 | 0.145 | 7.031 |
| Numba (parallel) | — | 1,620.142 | — | 2.888 |
| SciPy (cKDTree) | — | 3,173.380 | — | 3.611 |
| scikit-learn (brute) | — | 11,793.363 | — | 11.583 |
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
| Parakeet (NumPy style) · untiled | 6.394 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.142 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.408 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.156 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.138 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.203 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.152 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.218 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.137 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.440 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.155 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.438 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.332 | 1,896.922 | 1.867 | 2.377 |
| Parakeet (par.nn helpers) | 68.347 | 1,894.735 | 0.332 | 2.216 |
| Parakeet (comprehension) | 67.969 | 1,440.817 | 0.992 | 1.694 |
| Parakeet (par.* combinators) | 68.345 | 1,907.968 | 0.333 | 2.193 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.798 | — | 0.093 | — |
| torch.compile | 37.413 | — | 3.725 | — |
| torch.compile (broadcast) | 98.652 | — | 3.034 | — |
| JAX jit | 149.713 | — | 6.990 | — |
| JAX jit (blocked GEMM) | 50.260 | 4,779.116 | 1.557 | 5.782 |
| PyKeOps | 46.478 | 2,363.130 | 0.138 | 7.518 |
| Numba (parallel) | — | 2,462.657 | — | 4.217 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.832 | 2,929.934 | 2.311 | 3.212 |
| Parakeet (par.nn helpers) | 27.907 | 2,949.761 | 0.343 | 3.201 |
| Parakeet (par.* combinators) | 46.121 | 5,842.905 | 2.909 | 7.142 |
| CuPy | 125.946 | — | 5.059 | — |
| PyTorch SDPA | 14.231 | 177.341 | 0.060 | 0.199 |
| torch.compile | 14.391 | — | 0.107 | — |
| JAX jit | 23.690 | — | 3.344 | — |
| JAX jit (causal SDPA) | 23.662 | 2,039.552 | 0.494 | 2.043 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. The CPU tree benchmark trains a depth-six tree on balanced and skewed inputs.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 11.582 | 14.347 | 0.411 | 0.348 |
| Parakeet (comprehension) | 11.581 | 19.748 | 0.369 | 0.322 |
| Parakeet (NumPy broadcast) | 11.584 | 19.565 | 0.269 | 0.312 |
| Parakeet (for loop) | 11.581 | 16.382 | 0.308 | 0.301 |
| CuPy | 22.707 | — | 0.852 | — |
| PyTorch (scatter_add) | 22.694 | 65.983 | 0.059 | 0.102 |
| torch.compile | 11.377 | — | 0.806 | — |
| JAX jit | 12.101 | — | 0.145 | — |
| JAX jit (segment sum) | 21.389 | 67.024 | 0.136 | 0.174 |
| Numba (parallel) | — | 22.793 | — | 2.647 |
| Numba (serial) | — | 43.533 | — | 0.733 |
| NumPy | — | 113.550 | — | 0.115 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 24.357 | 0.873 |
| Parakeet (pure BFS, multicore) | 11.869 | 0.929 |
| Parakeet (BFS->DFS, 1T) | 26.059 | 1.087 |
| Parakeet (BFS->DFS, multicore) | 13.198 | 1.097 |
| scikit-learn (HistGB) | 67.496 | 0.108 |
| LightGBM (1 tree) | 4.857 | 0.037 |
| XGBoost (hist, 1 tree) | 3.445 | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (pure BFS, 1T) | 9.990 | 0.012 |
| Parakeet (pure BFS, multicore) | 7.108 | 0.008 |
| Parakeet (BFS->DFS, 1T) | 10.305 | 0.011 |
| Parakeet (BFS->DFS, multicore) | 6.621 | 0.007 |
| scikit-learn (HistGB) | 54.692 | 0.066 |
| LightGBM (1 tree) | 7.095 | 0.027 |
| XGBoost (hist, 1 tree) | 3.292 | 0.011 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.878 | 9,564.860 | 1.396 | 9.755 |
| Parakeet (par.nn helpers) | 38.179 | 7,709.125 | 0.241 | 7.926 |
| Parakeet (par.* combinators) | 91.643 | 158,646.363 | 1.397 | 187.330 |
| CuPy | 77.440 | — | 0.601 | — |
| PyTorch (cross_entropy) | 21.302 | 834.733 | 0.021 | 0.973 |
| torch.compile | 13.969 | — | 1.601 | — |
| JAX jit | 16.281 | — | 4.774 | — |
| JAX jit (blocked logsumexp) | 22.983 | 1,877.793 | 1.175 | 1.783 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, 1.28.16 baseline → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 1.089 | 1.938 | 0.018 / 0.332 | 96 → 87 | 6.65e-05 |
| Medium | 4.363 | 5.825 | 0.013 / 0.465 | 178 → 149 | 6.58e-05 |
| Large | 15.273 | 17.938 | 2.704 / 2.554 | 307 → 193 | 5.56e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 7.459 | 57.880 | 0.726 | 0.427 | 0 | 0 | — |
| Parakeet functional FP32 | 5.127 | 48.445 | 16.030 | 11.630 | 7.8e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.906 | — | 21.962 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 8.638 | — | 8.879 | — | 7.2e-05 | — | 124 |
| Parakeet resident TF32 | 1.198 | — | 14.681 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 1.089 | — | 9.981 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 5.417 | — | 21.981 | — | 7.7e-05 | — | 106 |
| torch.compile FP32 | 3.738 | 13.003 | 16.117 | 30.713 | 5.8e-08 | 1e-07 | — |
| torch.compile TF32 | 3.783 | — | 5.804 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.847 | — | 9.653 | — | 7e-05 | — | — |
| JAX jit FP32 | 3.050 | 33.504 | 43.043 | 1.554 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 3.502 | — | 15.258 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.170 | 34.600 | 11.208 | 0.795 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.938 | — | 5.767 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 45.821 | — | 12.838 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 17.897 | 198.428 | 0.045 | 0.597 | 0 | 0 | — |
| Parakeet functional FP32 | 24.656 | 321.027 | 25.461 | 28.168 | 2.1e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 8.415 | — | 20.252 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.419 | — | 14.812 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.833 | — | 36.725 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.363 | — | 23.319 | — | 7.9e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 10.741 | — | 27.938 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 8.388 | 159.005 | 12.282 | 14.627 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 6.271 | — | 9.499 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 6.513 | — | 10.427 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 12.095 | 283.795 | 57.283 | 1.488 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 6.961 | — | 19.812 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 10.632 | 270.106 | 17.447 | 1.381 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 5.825 | — | 7.816 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 337.575 | — | 29.574 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.197 | 1,187.637 | 0.146 | 1.999 | 0 | 0 | — |
| Parakeet functional FP32 | 102.567 | 1,461.724 | 57.287 | 55.827 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 28.448 | — | 48.996 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.724 | — | 24.829 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 26.105 | — | 71.285 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 15.273 | — | 44.883 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 29.350 | — | 64.245 | — | 8.1e-05 (5 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.264 | 645.497 | 18.110 | 20.907 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.477 | — | 13.403 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.546 | — | 11.817 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.614 | 1,175.345 | 56.441 | 2.830 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.334 | — | 21.255 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.509 | 1,217.216 | 18.811 | 2.567 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.938 | — | 9.560 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,784.835 | — | 52.847 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.29.0/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.143 | 0.490 |
| Parakeet TF32 PTX | 8.221 | 26.018 |
| Parakeet TF32 NVRTC | 7.315 | 24.064 |
| Parakeet TF32 nvcc | 7.394 | 24.364 |
| torch.compile FP32 | 8.267 | 10.630 |
| torch.compile TF32 | 3.915 | 6.325 |
| torch.compile SDPA TF32 | 4.016 | 6.701 |
| JAX jit FP32 | 10.772 | 43.108 |
| JAX jit TF32 | 6.303 | 15.129 |
| JAX tuned (QKV + SDPA) FP32 | 9.985 | 13.073 |
| JAX tuned (QKV + SDPA) TF32 | 5.463 | 5.962 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 29.976 | 1,223.058 | 0.410 | 2.843 |
| Parakeet (2D comprehension) | 25.170 | 983.807 | 0.302 | 1.205 |
| PyTorch (CUDA eager) | 301.875 | — | 0.378 | — |
| PyTorch (CUDA torch.compile) | 16.214 | — | 76.892 | — |
| JAX (CUDA jit) | 25.543 | — | 4.391 | — |
| Numba (parallel) | — | 975.769 | — | 1.834 |
| PyTorch (shifted stencil) | — | 16,058.162 | — | 14.694 |
| JAX (jit shifted stencil) | — | 1,921.663 | — | 2.890 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 47.228 | 745.950 | 1.569 | 1.268 |
| Parakeet (online parfor, O(N) mem) | 1,177.138 | 1,153.287 | 1.455 | 1.407 |
| PyTorch (CUDA eager) | 47.181 | — | 0.267 | — |
| PyTorch (CUDA torch.compile) | 15.978 | — | 18.457 | — |
| JAX (CUDA jit) | 12.289 | — | 4.079 | — |
| SciPy (cdist + logsumexp) | — | 22,226.029 | — | 22.393 |
| Numba (parallel online) | — | 1,169.139 | — | 3.232 |
| PyTorch (cdist + logsumexp) | — | 2,989.894 | — | 3.135 |
| JAX (jit + logsumexp) | — | 1,099.849 | — | 1.246 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 11.500 | 633.660 | 0.237 | 0.805 |
| Parakeet (NumPy vectorized) | 11.836 | 604.933 | 0.424 | 1.045 |
| PyTorch (CUDA eager) | 874.334 | — | 0.875 | — |
| JAX (CUDA jit) | 34.537 | — | 0.153 | — |
| NumPy (vectorized RK4) | — | 52,164.169 | — | 61.883 |
| Numba (parallel) | — | 617.718 | — | 1.327 |
| PyTorch (vectorized RK4) | — | 10,477.248 | — | 11.397 |
| JAX (jit + fori_loop) | — | 5,233.801 | — | 5.379 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 912.491 | 797.397 | 1.074 | 1.106 |
| Parakeet (par.value_and_grad) | 74.988 | 2,266.343 | 0.695 | 2.715 |
| Parakeet (closed-form grad) | 73.338 | 2,509.519 | 0.699 | 2.529 |
| PyTorch (CUDA autograd) | 35.158 | — | 0.096 | — |
| JAX (CUDA jit + value_and_grad) | 31.260 | — | 0.336 | — |
| NumPy (vectorized GD) | — | 2,674.768 | — | 2.733 |
| Numba (parallel) | — | 716.478 | — | 2.058 |
| PyTorch (autograd GD) | — | 5,468.008 | — | 5.386 |
| JAX (jit + value_and_grad) | — | 4,019.563 | — | 4.193 |
| scikit-learn (L-BFGS solver) | — | 612.086 | — | 0.641 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.347 | 26.142 | 0.294 | 0.601 |
| JAX (sorted segment sum) | 6.522 | — | 0.140 | — |
| Parakeet (comprehension) | — | 23.733 | — | 0.311 |
| Parakeet (loop, 1T) | — | 27.058 | — | 0.322 |
| SciPy (scipy.sparse CSR) | — | 56.585 | — | 0.071 |
| Numba (parallel) | — | 40.452 | — | 1.130 |
| PyTorch (sparse CSR mm) | — | 24.914 | — | 0.053 |
| JAX (jit segment_sum) | — | 191.711 | — | 0.408 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.444 | 2.079 | 0.297 | 0.518 |
| JAX (batched anti-diagonals) | 3.783 | — | 0.120 | — |
| Parakeet (loop, 1T) | — | 27.960 | — | 0.243 |
| Numba (parallel) | — | 3.007 | — | 0.977 |
| NumPy (anti-diagonal batched) | — | 1,053.622 | — | 1.065 |
| PyTorch (anti-diagonal batched) | — | 164.920 | — | 0.196 |
| JAX (vmap + lax.scan) | — | 62.136 | — | 0.408 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.470 | 3.224 | 0.336 | 0.291 |
| JAX (jit + lax.scan) | 2.974 | 35.314 | 0.119 | 0.227 |
| NumPy (batched vectorized) | — | 364.971 | — | 0.375 |
| Numba (parallel) | — | 3.038 | — | 1.542 |
| PyTorch (batched vectorized) | — | 70.383 | — | 0.080 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.250 | 16.141 | 0.301 | 1.837 |
| Parakeet (par.map) | 0.254 | — | 0.238 | — |
| Parakeet (comprehension) | 0.232 | 12.310 | 0.229 | 0.209 |
| PyTorch (torch.compile) | 0.126 | — | 2.264 | — |
| PyTorch (eager) | 0.662 | — | 0.051 | — |
| JAX (jit) | 0.268 | — | 0.147 | — |
| Parakeet (par operators) | — | 11.313 | — | 0.223 |
| Parakeet (loop, 1T) | — | 16.623 | — | 0.225 |
| NumPy (broadcast) | — | 150.951 | — | 0.172 |
| Numba (parallel) | — | 3.823 | — | 1.012 |
| Numba (1T) | — | 86.124 | — | 0.357 |
| PyTorch (CPU) | — | 18.500 | — | 0.100 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.199 | — | 0.225 | — |
| Parakeet (comprehension) | 0.213 | 3.784 | 0.234 | 0.209 |
| JAX (jit) | 4.268 | — | 0.103 | — |
| Parakeet (par operators) | — | 3.851 | — | 0.231 |
| Parakeet (loop, 1T) | — | 89.359 | — | 0.276 |
| NumPy (vectorized) | — | 532.248 | — | 0.572 |
| Numba (parallel) | — | 6.908 | — | 0.656 |
| Numba (1T) | — | 84.127 | — | 0.289 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.096 | — | 0.216 | — |
| Parakeet (NumPy) | 2.369 | 21.640 | 1.563 | 0.580 |
| Parakeet (comprehension) | 9.165 | 3.683 | 1.599 | 0.264 |
| PyTorch (torch.compile) | 0.395 | — | 0.964 | — |
| JAX (jit) | 0.401 | — | 1.544 | — |
| Parakeet (par operators) | — | 2.593 | — | 0.222 |
| Parakeet (loop, 1T) | — | 58.663 | — | 0.298 |
| NumPy (broadcast) | — | 1,020.542 | — | 0.997 |
| Numba (parallel) | — | 3.624 | — | 0.594 |
| PyTorch (broadcast) | — | 105.348 | — | 0.093 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.962 | 16.272 | 0.456 | 0.411 |
| Parakeet (par.parfor) | 24.352 | — | 0.277 | — |
| Parakeet (comprehension) | 0.744 | 17.661 | 0.291 | 0.338 |
| PyTorch (torch.compile) | 0.280 | — | 2.626 | — |
| JAX (jit) | 2.112 | — | 0.057 | — |
| Parakeet (par operators) | — | 9.263 | — | 0.290 |
| Parakeet (loop, 1T) | — | 58.592 | — | 0.342 |
| NumPy (slicing) | — | 25.021 | — | 0.028 |
| Numba (parallel) | — | 10.288 | — | 0.537 |
| PyTorch (conv2d) | — | 45.764 | — | 0.069 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.565 | — | 0.233 | — |
| JAX (associative_scan) | 0.806 | — | 1.270 | — |
| Parakeet (parallel scan) | — | 16.361 | — | 0.237 |
| Parakeet (SciPy lfilter) | — | 14.908 | — | 0.238 |
| Parakeet (1T) | — | 29.679 | — | 0.218 |
| SciPy (lfilter) | — | 62.587 | — | 0.066 |
| Numba (1T) | — | 22.802 | — | 0.159 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.136 | 13.528 | 0.666 | 0.518 |
| Parakeet (comprehension) | 4.125 | 13.511 | 0.584 | 0.509 |
| PyTorch (torch.compile) | 0.359 | — | 1.470 | — |
| JAX (jit) | 0.823 | — | 0.379 | — |
| Parakeet (loop, 1T) | — | 305.193 | — | 0.814 |
| NumPy (matmul + add.at) | — | 135.164 | — | 0.143 |
| Numba (parallel) | — | 12.835 | — | 3.162 |
| PyTorch (cdist + scatter) | — | 20.461 | — | 0.050 |
| scikit-learn (KMeans, 1 iter) | — | 56.550 | — | 0.101 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The alignment, structure and fingerprint workloads use the dataset and sizes named in each figure. The JSON includes the dataset identity for long-read mapping. The mapping benchmark compares in-memory k-mer pseudoalignment with minimap2 alignment. Salmon quantification includes CLI startup and file I/O. The Isovar reference performs exhaustive branching from preconstructed reads, while the array implementations bound contig enumeration.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.29.0/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | Unsupported | — | — | — |
| Parakeet (Myers, multicore) | — | 1.010 | — | 0.694 |
| Parakeet (Myers, 1T) | — | 4.618 | — | 0.252 |
| Parakeet (naive DP, multicore) | — | 5.324 | — | 0.289 |
| edlib (C++ Myers) | — | 8.127 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.363 | — | 0.006 |
| Numba (parallel) | — | 0.861 | — | 2.917 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.667 | — | 1.209 | — |
| PyTorch (torch.compile float32) | 0.749 | — | 2.106 | — |
| Parakeet (tiled, multicore) | — | 46.239 | — | 4.088 |
| Parakeet (tiled, 1T) | — | 59.496 | — | 0.484 |
| Parakeet (naive loop, 1T) | — | 72.221 | — | 0.273 |
| RDKit (C++ BulkTanimoto) | — | 372.981 | — | 0.371 |
| Numba (parallel) | — | 3.412 | — | 0.960 |
| SciPy (cdist jaccard) | — | 8,188.227 | — | 8.139 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | Unsupported | — | — | — |
| Parakeet (comprehension) | Unsupported | — | — | — |
| PyTorch (batched SVD) | 1.796 | 8.560 | 0.677 | 0.053 |
| Parakeet (par.map, multicore) | — | 1.755 | — | 3.712 |
| Parakeet (comprehension, multicore) | — | 1.878 | — | 3.501 |
| Parakeet (naive loop, 1T) | — | 16.039 | — | 2.488 |
| NumPy (batched SVD) | — | 27.185 | — | 0.031 |
| Biotite (batched f32) | — | 26.946 | — | 0.028 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 16.350 | — | 0.401 | — |
| PyTorch (scatter_add) | 0.842 | — | 0.029 | — |
| Parakeet (scatter, multicore) | — | 26.597 | — | 0.354 |
| Parakeet (scatter, 1T) | — | 23.685 | — | 0.245 |
| Parakeet (naive loop, 1T) | — | 19.991 | — | 0.530 |
| NumPy (6× bincount) | — | 38.246 | — | 0.039 |
| Numba (1T) | — | 7.774 | — | 0.276 |
| Numba (parallel) | — | 89.224 | — | 3.668 |
| PyTorch (scatter) | — | 16.781 | — | 0.028 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.196 | 1.495 | 0.560 | 0.419 |
| Parakeet (par.parfor) | 0.197 | 1.616 | 0.339 | 0.343 |
| Parakeet (NumPy) | 0.462 | 7.242 | 2.425 | 3.050 |
| PyTorch (torch.compile) | 0.078 | — | 1.786 | — |
| JAX (jit) | 0.260 | — | 0.325 | — |
| Parakeet (loop, 1T) | — | 11.478 | — | 0.320 |
| NumPy (broadcast) | — | 35.713 | — | 0.037 |
| Biotite (dihedral) | — | 46.579 | — | 0.046 |
| Numba (parallel) | — | 1.437 | — | 1.095 |
| PyTorch (vectorized) | — | 10.544 | — | 0.013 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.663 | — | 0.393 | — |
| Parakeet (filter_pairs) | 1.975 | — | 0.315 | — |
| PyTorch (cdist + nonzero) | 0.839 | — | 0.031 | — |
| Parakeet (cell list, multicore) | — | 1.843 | — | 0.929 |
| Parakeet (filtered comprehension) | — | 2.131 | — | 0.330 |
| Parakeet (par.filter_pairs) | — | 3.566 | — | 0.304 |
| Parakeet (loop, 1T) | — | 17.041 | — | 0.317 |
| SciPy (cKDTree.query_pairs) | — | 6.293 | — | 0.007 |
| Biotite (CellList) | — | 8.284 | — | 0.009 |
| Numba (parallel O(N^2)) | — | 5.618 | — | 1.551 |
| SciPy (cdist full matrix) | — | 110.999 | — | 0.136 |

### Affine-gap Gotoh + traceback (200 × 128 bp)

![Affine-gap Gotoh + traceback (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (score-only, multicore) | 1.384 | 1.063 |
| Parakeet (traceback, multicore) | 1.712 | 0.685 |
| Parakeet (traceback, 1T) | 15.739 | 0.631 |
| Biopython (C PairwiseAligner) | 16.347 | 0.018 |
| Biotite (Cython align_optimal) | 25.483 | 0.028 |
| parasail (C SIMD) | 14.009 | 0.013 |
| Numba (parallel) | 1.592 | 1.662 |

### SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)

![SSHash + delta-map long-read RNA (1.57 Mbp, 30 isoforms)](assets/bench-bio-rna-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore) | 1.660 | 0.618 |
| Parakeet (c, 1T) | 10.107 | 0.566 |
| minimap2 (mappy, multithreaded) | 100.223 | 0.106 |
| minimap2 (mappy, 1T) | 1,318.695 | 1.314 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling parfor) | 188.832 | 0.669 |
| Parakeet (read comprehension) | 201.357 | 0.974 |
| Parakeet (rolling loop, 1T) | 509.593 | 0.889 |
| Numba (parallel rolling) | 553.432 | 4.563 |
| Biotite (KmerAlphabet) | 6,737.558 | 12.238 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (rolling EC + EM, multicore) | 9.313 | 0.889 |
| Parakeet (k-mer + EM, multicore) | 145.818 | 0.804 |
| Parakeet (rolling EC + EM, 1T) | 81.603 | 0.831 |
| salmon quant (C++ CLI, multithreaded) | 1,022.039 | 1.040 |
| minimap2 (mappy, multithreaded) + EM | 4,453.395 | 4.335 |
| Numba (parallel EC + EM) | 70.490 | 6.050 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.parfor, 32T) | 4.583 | 2.173 |
| Parakeet (1T) | 29.410 | 0.033 |
| Numba (parallel, 32T) | 11.871 | 15.067 |
| isovar (openvax Python) | 17,054.672 | 17.947 |
| Python (pure reference) | 2,650.464 | 2.658 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants measure the array computation on already-converted inputs.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy + scatter) | 1.653 | 0.586 |
| Parakeet (pandas, dense keys) | 3.194 | 0.935 |
| Parakeet (SeriesGroupBy .agg) | 3.374 | 0.659 |
| Parakeet (pandas, dynamic keys) | 29.435 | 0.875 |
| Parakeet (direct pd.DataFrame) | 57.720 | 0.058 |
| pandas (eager) | 19.293 | 0.026 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 51.675 | 0.741 |
| Parakeet (direct pd.DataFrame) | 70.001 | 0.053 |
| pandas (eager) | 16.100 | 0.029 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 13.088 | 0.959 |
| Parakeet (direct pd.DataFrame) | 17.351 | 0.024 |
| pandas (eager) | 8.139 | 0.018 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.463 | 0.340 |
| Parakeet (direct pd.DataFrame) | 6.901 | 0.009 |
| pandas (eager) | 4.875 | 0.011 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 2.230 | 0.530 |
| Parakeet (direct pd.Series) | 4.572 | 0.004 |
| pandas (eager) | 21.158 | 0.037 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 23.980 | 0.538 |
| Parakeet (direct pd.Series) | 8.338 | 0.023 |
| pandas (eager) | 25.948 | 0.036 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 1.695 | 0.559 |
| pandas (eager, object str) | 17.840 | 0.021 |
| Parakeet (direct pd.Series Arrow) | 1.938 | 0.002 |
| pandas (eager, pyarrow str) | 18.108 | 0.021 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 10.542 | 0.610 |
| Parakeet (direct pd.Series Float64) | 11.419 | 0.013 |
| pandas (eager) | 26.605 | 0.029 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parakeet.pandas) | 4.256 | 0.385 |
| Parakeet (direct pd.DataFrame) | 8.200 | 0.009 |
| pandas (eager) | 23.963 | 0.029 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (@par.record class) | 0.453 | 0.213 |
| Python class + NumPy (eager) | 1.445 | 0.002 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (set comprehension) | 2.281 | 0.180 |
| Parakeet (Alphabet LUT) | 1.086 | 0.176 |
| Parakeet (loop, 1T) | 2.717 | 0.149 |
| NumPy (broadcast) | 14.275 | 0.016 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.569 | 0.625 |
| Parakeet (comprehension) | 0.535 | 0.391 |
| Parakeet (par.* combinators) | 0.540 | 0.388 |
| Parakeet (par.map) | 0.495 | 0.381 |
| Parakeet (for loop) | 0.507 | 0.385 |
| Numba (parallel) | 0.343 | 1.095 |
| Faiss (IndexFlatL2) | 0.062 | 0.004 |
| SciPy (cKDTree) | 8.431 | 0.011 |
| scikit-learn (brute) | 1.288 | 0.022 |
| PyKeOps | 0.085 | 5.223 |
| PyTorch (cdist) | 0.406 | 0.019 |
| NumPy | 16.102 | 0.018 |
| JAX jit (blocked GEMM) | 0.634 | 0.235 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.265 | 0.479 |
| Parakeet (par.nn helpers) | 1.221 | 0.330 |
| Parakeet (comprehension) | 0.874 | 0.295 |
| Parakeet (par.* combinators) | 1.296 | 0.337 |
| Parakeet (for loop) | 2.856 | 0.321 |
| Numba (parallel) | 0.790 | 1.774 |
| PyKeOps | 0.191 | 4.796 |
| SciPy (cdist) | 1.378 | 0.007 |
| PyTorch (cdist) | 0.621 | 0.005 |
| NumPy | 15.794 | 0.015 |
| JAX jit (blocked GEMM) | 2.450 | 0.088 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.811 | 0.002 |
| Parakeet (comprehension) | 1.655 | 0.002 |
| Parakeet (par.* combinators) | 1.707 | 0.002 |
| Parakeet (par.map) | 1.507 | 0.002 |
| Parakeet (for loop) | 1.573 | 0.001 |
| Numba (parallel) | 4.969 | 0.004 |
| Faiss (IndexFlatL2) | 1.019 | 0.004 |
| SciPy (cKDTree) | 12.824 | 0.019 |
| scikit-learn (brute) | 18.332 | 0.019 |
| PyKeOps | 2.174 | 0.006 |
| PyTorch (cdist) | 1.339 | 0.018 |
| NumPy | 321.449 | 0.311 |
| JAX jit (blocked GEMM) | 5.173 | 0.166 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 4.589 | 0.005 |
| Parakeet (par.nn helpers) | 4.635 | 0.005 |
| Parakeet (comprehension) | 3.668 | 0.004 |
| Parakeet (par.* combinators) | 4.491 | 0.007 |
| Parakeet (for loop) | 20.893 | 0.019 |
| Numba (parallel) | 6.033 | 0.006 |
| PyKeOps | 4.517 | 0.029 |
| SciPy (cdist) | 80.421 | 0.087 |
| PyTorch (cdist) | 23.768 | 0.032 |
| NumPy | 387.422 | 0.360 |
| JAX jit (blocked GEMM) | 10.646 | 0.115 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.259 | 0.302 |
| Parakeet (par.nn helpers) | 2.130 | 0.313 |
| Parakeet (par.* combinators) | 11.405 | 1.036 |
| PyTorch SDPA | 0.436 | 0.004 |
| NumPy | 6.280 | 0.014 |
| JAX jit (causal SDPA) | 3.432 | 0.100 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.132 | 0.309 |
| Parakeet (par.nn helpers) | 2.129 | 0.305 |
| Parakeet (par.* combinators) | 46.250 | 0.317 |
| PyTorch (cross_entropy) | 0.462 | 0.004 |
| NumPy | 3.992 | 0.009 |
| JAX jit (blocked logsumexp) | 4.007 | 0.155 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.683 | 0.284 |
| Parakeet (comprehension) | 0.651 | 0.292 |
| Parakeet (NumPy broadcast) | 0.653 | 0.282 |
| Parakeet (for loop) | 0.654 | 0.266 |
| Numba (parallel) | 0.678 | 2.515 |
| Numba (serial) | 0.260 | 0.377 |
| PyTorch (scatter_add) | 0.486 | 0.001 |
| NumPy | 0.718 | 0.001 |
| JAX jit (segment sum) | 0.764 | 0.093 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

The first 32-core projection run on this revision exceeded the FP64 reference tolerance on a subset of its 1,024 rows. A fresh allocation passed with the same revision, seed and tolerances. In a separate ten-call diagnostic, the largest absolute discrepancy across Parakeet, eager PyTorch and compiled PyTorch was 6.9 × 10⁻⁸. The CPU bundle retains the rejected run and its mismatch coordinates. The intermittent discrepancy remains unexplained.

Each worker checked out the measured v1.29.0 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`2bfb6950558c`](https://github.com/iskandr/parakeet/commit/2bfb6950558c32814eaf287deb19f2c932f1f3af).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-O7OWpJTdINhRHTZANyBQSv) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-Sz2phJ87la2ce5Y0SqvKHP) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-HfEMevaf09hmYxbEjB8tOQ) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-LnImMD9sXnX9YiV9K1p7ov) · [local_containers](https://modal.com/apps/iskandr/main/ap-QldxJDlNosBG5YpVp3At2d) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-dJy8scXXG8tqJSsIcK7GE3) · [index_networks](https://modal.com/apps/iskandr/main/ap-vYt7HFxH3nqt1bj5h1VccT) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-cRu0aWW67Bt0PydU6tKAH4) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-SEeQ00MiPGo6WEgSLcxfEN) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-vz2Ildrhu7Rw37HB9TY9VI) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-2EFaLPZA03FVuAPSJZic6n) · [torch_interop](https://modal.com/apps/iskandr/main/ap-ghxAPg9zPdLRawdJcMnRit) · [nanogpt](https://modal.com/apps/iskandr/main/ap-nhGAFpTicBofYsZbS9Kt9s) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-o7VWUofMLnnqm5KhxAkAVg)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-4k8RmBZQ52qJPCyaUFpAYC) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-Hjj3KSoCNbG2eGtVRIBWBs) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-iYpFjVRhtzFvyPePffYKky) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-hLcbt8bdAIx7hUqdMGOZp0) · [local_containers](https://modal.com/apps/iskandr/main/ap-ei403yYK0UfGZMuibGFhXN) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-WPovfenKqKCBmAbQZd29F2) · [index_networks](https://modal.com/apps/iskandr/main/ap-FmOVW1X0VcJ9S27qhncsho) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-ZiIadSLLSCRQeKZqUYeRM0) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-jJK6H4PK5bWnXMLrOHbLzQ) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-oha9noidJDIyfCXcjY1Iyo) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-Y8QtMNde7Egr9rp7wq1q3I) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-PfhXY0UWKznGLl6T2zAUZw) · [torch_interop](https://modal.com/apps/iskandr/main/ap-WO5UdU40euWpcuigaV52Z1) · [nanogpt](https://modal.com/apps/iskandr/main/ap-TcwixGZYY8hNbKNQyzEfMq) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-8Ktv5ccysbfDbJfC2e5WKF)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.29.0/benchmarks)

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
| Parakeet (planned) | 0.231 | 0.492 | 0.895 | 0.355 |
| Parakeet (source order) | 213.665 | 6.362 | 1.321 | 0.141 |
| JAX jit (factored) | 0.310 | 0.901 | 0.262 | 0.108 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.208 | 0.223 | 0.601 | 0.138 |
| Parakeet (source order) | 0.754 | 0.242 | 0.481 | 0.125 |
| JAX jit (factored) | 0.301 | 0.065 | 0.207 | 0.037 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.175 | 0.257 | 0.593 | 0.155 |
| Parakeet (source order) | 1.012 | 0.981 | 0.551 | 0.138 |
| JAX jit (factored) | 0.304 | 0.387 | 0.171 | 0.043 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.324 | 0.605 | 0.794 | 0.139 |
| Parakeet (separate projections) | 0.376 | 0.593 | 0.761 | 0.006 |
| JAX jit (factored) | 0.518 | 1.993 | 4.292 | 0.048 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.588 | 3.208 | 1.115 | 0.641 |
| JAX jit (sorted segment reductions) | 0.613 | 5.973 | 0.604 | 0.497 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner. The JAX comparator operates on whole hyperplanes and retains the previous two planes.

<!-- measurements wavefront_stencils -->

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.738 | 1.053 | 0.553 | 0.408 |
| JAX jit (rolling hyperplanes) | 3.849 | 1.750 | 0.268 | 0.226 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.777 | 2.460 | 0.397 | 0.610 |
| Parakeet (Arrow input) | 3.827 | 6.007 | 0.269 | 0.278 |
| pandas Categorical | — | 0.053 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.211 | 1.168 | 0.231 | 0.210 |
| JAX jit (static dictionary) | 0.198 | 0.339 | 0.098 | 0.119 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.285 | 1.026 | 0.346 | 0.509 |
| JAX jit (packed gather) | 0.268 | 0.737 | 0.152 | 0.147 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.387 | 16.877 | 0.003 | 0.582 |
| PyTorch eager | 0.205 | 0.939 | 0.001 | 0.004 |
| torch.compile | 0.225 | 0.478 | 0.996 | 2.440 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.628 | 1.553 | 1.332 | 0.578 |
| PyTorch eager | 0.041 | 0.554 | 0.113 | 0.037 |
| torch.compile | 0.058 | 0.267 | 3.439 | 18.358 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.614 | 3.032 | 2.393 | 0.993 |
| xarray with CuPy | 0.565 | — | 0.408 | — |
| xarray with NumPy | — | 7.797 | — | 0.013 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.032 | 3.032 | 0.739 | 1.275 |
| xarray with CuPy | 0.752 | — | 0.157 | — |
| xarray with NumPy | — | 8.866 | — | 0.015 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.365 | 3.531 | 0.477 | 0.349 |
| CuPy sparse | 0.564 | — | 9.130 | — |
| SciPy sparse | — | 6.559 | — | 0.012 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 2.722 | 2.256 | 0.557 | 0.392 |
| CuPy | 1.815 | — | 6.223 | — |
| Parakeet (Arrow batch to result) | 4.423 | 3.196 | 0.005 | 0.003 |
| NumPy | — | 0.663 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 9.119 | 24.238 | 2.770 | 0.969 |
| CuPy | 0.931 | — | 7.174 | — |
| NumPy | — | 4.657 | — | 0.006 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.29.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.971 | 1.099 | 1.519 | 1.054 |
| CuPy | 0.874 | — | 6.159 | — |
| NumPy | — | 10.146 | — | 0.010 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.428 | 1.399 | 0.938 | 0.705 |
| CuPy | 0.491 | — | 1.105 | — |
| NumPy | — | 0.815 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.306 | 0.939 | 1.444 | 0.508 |
| CuPy | 0.314 | — | 0.283 | — |
| NumPy | — | 0.564 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.463 | 2.112 | 0.893 | 0.770 |
| CuPy | 0.862 | — | 0.093 | — |
| NumPy | — | 1.393 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.292 | 1.011 | 0.328 | 0.284 |
| CuPy | 0.129 | — | 0.421 | — |
| NumPy | — | 0.455 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.310 | 0.307 | 0.230 | 0.204 |
| RDKit bulk (CPU) | 0.026 | 0.042 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 9.139 | 10.445 | 0.010 | 0.011 |
| RDKit parse and bulk (CPU) | 5.510 | 6.204 | 0.006 | 0.008 |

<!-- end measurements -->
