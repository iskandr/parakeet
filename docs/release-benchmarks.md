# Release benchmarks

<a id="overview"></a>

Parakeet v1.30.2 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.30.2) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.806 | 444.359 | 0.764 | 1.212 |
| Parakeet (comprehension) | 29.607 | 458.258 | 0.646 | 0.832 |
| Parakeet (par.* combinators) | 31.632 | 448.260 | 0.620 | 0.860 |
| Parakeet (par.map) | 29.555 | 452.826 | 0.263 | 0.914 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 40.358 | — | 0.250 | — |
| torch.compile | 17.636 | — | 6.178 | — |
| torch.compile (broadcast) | 73.575 | — | 6.876 | — |
| JAX jit | 130.116 | — | 0.375 | — |
| JAX jit (blocked GEMM) | 24.779 | 719.186 | 2.054 | 1.299 |
| Faiss (IndexFlatL2) | 18.154 | 1,124.425 | 0.111 | 1.183 |
| PyKeOps | 42.652 | 1,225.684 | 0.196 | 6.677 |
| Numba (parallel) | — | 1,653.828 | — | 2.921 |
| SciPy (cKDTree) | — | 2,898.730 | — | 3.480 |
| scikit-learn (brute) | — | 10,542.818 | — | 10.439 |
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
| Parakeet (NumPy style) · untiled | 7.808 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.174 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.830 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.194 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.190 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.243 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.210 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.259 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.171 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.460 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.194 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.467 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.344 | 1,992.907 | 1.927 | 2.444 |
| Parakeet (par.nn helpers) | 68.100 | 2,017.570 | 0.369 | 2.349 |
| Parakeet (comprehension) | 67.822 | 1,533.055 | 0.998 | 1.945 |
| Parakeet (par.* combinators) | 68.079 | 2,011.742 | 0.351 | 2.379 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 85.686 | — | 0.091 | — |
| torch.compile | 34.659 | — | 3.968 | — |
| torch.compile (broadcast) | 91.397 | — | 3.184 | — |
| JAX jit | 148.227 | — | 5.983 | — |
| JAX jit (blocked GEMM) | 49.014 | 4,893.618 | 1.699 | 7.474 |
| PyKeOps | 46.454 | 2,525.591 | 0.150 | 8.376 |
| Numba (parallel) | — | 2,504.235 | — | 4.423 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 28.174 | 3,290.055 | 2.327 | 3.658 |
| Parakeet (par.nn helpers) | 27.645 | 3,271.071 | 0.369 | 3.595 |
| Parakeet (par.* combinators) | 46.069 | 5,961.628 | 2.915 | 7.229 |
| CuPy | 122.797 | — | 5.096 | — |
| PyTorch SDPA | 12.899 | 241.565 | 0.070 | 0.276 |
| torch.compile | 12.863 | — | 0.123 | — |
| JAX jit | 22.375 | — | 3.595 | — |
| JAX jit (causal SDPA) | 22.425 | 2,214.539 | 0.546 | 2.387 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 13.475 | 18.521 | 0.445 | 0.365 |
| Parakeet (comprehension) | 13.481 | 24.749 | 0.395 | 0.325 |
| Parakeet (NumPy broadcast) | 13.480 | 27.929 | 0.297 | 0.328 |
| Parakeet (for loop) | 13.480 | 24.653 | 0.336 | 0.337 |
| CuPy | 26.349 | — | 0.903 | — |
| PyTorch (scatter_add) | 26.347 | 69.684 | 0.064 | 0.076 |
| torch.compile | 13.223 | — | 0.942 | — |
| JAX jit | 13.222 | — | 0.171 | — |
| JAX jit (segment sum) | 25.294 | 68.426 | 0.163 | 0.185 |
| Numba (parallel) | — | 24.559 | — | 2.851 |
| Numba (serial) | — | 42.874 | — | 0.854 |
| NumPy | — | 117.015 | — | 0.120 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 93.562 | — | 1.451 | — |
| Parakeet (BFS->DFS, CUDA) | 93.546 | — | 1.199 | — |
| XGBoost (CUDA hist, 1 tree) | 4.908 | — | 0.059 | — |
| Parakeet (pure BFS, 1T) | — | 29.494 | — | 1.193 |
| Parakeet (pure BFS, multicore) | — | 17.284 | — | 1.106 |
| Parakeet (BFS->DFS, 1T) | — | 27.895 | — | 1.257 |
| Parakeet (BFS->DFS, multicore) | — | 13.849 | — | 1.289 |
| scikit-learn (HistGB) | — | 72.144 | — | 0.148 |
| LightGBM (1 tree) | — | 5.389 | — | 0.039 |
| XGBoost (hist, 1 tree) | — | 3.551 | — | 0.015 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 52.740 | — | 0.053 | — |
| Parakeet (BFS->DFS, CUDA) | 52.487 | — | 0.053 | — |
| XGBoost (CUDA hist, 1 tree) | 4.760 | — | 0.007 | — |
| Parakeet (pure BFS, 1T) | — | 12.482 | — | 0.013 |
| Parakeet (pure BFS, multicore) | — | 6.802 | — | 0.008 |
| Parakeet (BFS->DFS, 1T) | — | 12.075 | — | 0.013 |
| Parakeet (BFS->DFS, multicore) | — | 7.224 | — | 0.007 |
| scikit-learn (HistGB) | — | 58.186 | — | 0.074 |
| LightGBM (1 tree) | — | 7.567 | — | 0.029 |
| XGBoost (hist, 1 tree) | — | 3.101 | — | 0.009 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.614 | 12,728.212 | 1.558 | 11.185 |
| Parakeet (par.nn helpers) | 37.597 | 12,093.213 | 0.263 | 12.815 |
| Parakeet (par.* combinators) | 86.582 | 149,089.536 | 1.609 | 149.692 |
| CuPy | 74.883 | — | 0.686 | — |
| PyTorch (cross_entropy) | 19.865 | 862.411 | 0.022 | 0.926 |
| torch.compile | 12.539 | — | 1.768 | — |
| JAX jit | 16.370 | — | 5.025 | — |
| JAX jit (blocked logsumexp) | 21.570 | 1,947.739 | 1.228 | 2.147 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 0.988 | 1.713 | 0.009 / 0.145 | 96 → 87 | 6.57e-05 |
| Medium | 4.253 | 4.941 | 0.017 / 0.113 | 178 → 149 | 6.58e-05 |
| Large | 16.575 | 17.704 | 0.072 / 1.539 | 307 → 193 | 5.64e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 4.350 | 34.055 | 0.488 | 0.153 | 0 | 0 | — |
| Parakeet functional FP32 | 4.731 | 45.696 | 10.580 | 10.093 | 8.5e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.133 | — | 15.601 | — | 7.7e-05 | — | 90 |
| Parakeet packed TF32 | 8.368 | — | 6.040 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 1.073 | — | 9.561 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 0.988 | — | 6.829 | — | 7.3e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.020 | — | 14.550 | — | 7.5e-05 | — | 106 |
| torch.compile FP32 | 2.445 | 16.780 | 11.347 | 28.576 | 3.1e-08 | 1e-07 | — |
| torch.compile TF32 | 2.441 | — | 3.933 | — | 7.3e-05 | — | — |
| torch.compile SDPA TF32 | 2.510 | — | 7.061 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.637 | 37.176 | 31.809 | 1.693 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 2.080 | — | 11.204 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 2.146 | 33.318 | 7.970 | 0.788 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.713 | — | 4.393 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 48.356 | — | 11.656 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 13.092 | 201.865 | 0.022 | 0.575 | 0 | 0 | — |
| Parakeet functional FP32 | 23.424 | 344.789 | 17.200 | 26.572 | 2.4e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 7.422 | — | 14.467 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.077 | — | 9.767 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 5.715 | — | 24.465 | — | 7.7e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 4.253 | — | 16.531 | — | 7.8e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 9.252 | — | 20.720 | — | 7.9e-05 | — | 191 |
| torch.compile FP32 | 9.081 | 173.063 | 8.532 | 13.547 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 3.943 | — | 6.361 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 4.051 | — | 7.254 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.099 | 282.448 | 42.411 | 1.413 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.819 | — | 15.044 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 9.739 | 275.398 | 12.862 | 1.207 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.941 | — | 6.135 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 342.372 | — | 26.766 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 52.965 | 1,078.442 | 0.069 | 1.928 | 0 | 0 | — |
| Parakeet functional FP32 | 101.702 | 1,836.604 | 36.029 | 53.490 | 2.6e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 23.456 | — | 30.250 | — | 8.2e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 150.633 | — | 17.122 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.650 | — | 48.920 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 16.575 | — | 32.642 | — | 8.1e-05 (4 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 27.580 | — | 42.532 | — | 8.2e-05 (5 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.232 | 715.091 | 12.822 | 19.869 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 16.167 | — | 8.960 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 15.894 | — | 7.990 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.850 | 1,349.712 | 43.162 | 2.715 | 1.9e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.212 | — | 16.621 | — | 8.1e-05 (5 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.148 | 1,384.895 | 13.810 | 2.893 | 1.9e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 17.704 | — | 7.286 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,898.450 | — | 56.801 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.30.2/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.495 | 0.723 |
| Parakeet TF32 PTX | 10.029 | 36.017 |
| Parakeet TF32 NVRTC | 8.012 | 34.526 |
| Parakeet TF32 nvcc | 8.207 | 34.179 |
| torch.compile FP32 | 8.472 | 16.226 |
| torch.compile TF32 | 6.117 | 9.065 |
| torch.compile SDPA TF32 | 7.367 | 9.595 |
| JAX jit FP32 | 12.219 | 59.734 |
| JAX jit TF32 | 5.751 | 19.282 |
| JAX tuned (QKV + SDPA) FP32 | 10.472 | 17.913 |
| JAX tuned (QKV + SDPA) TF32 | 5.468 | 7.478 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.539 | 1,286.118 | 0.551 | 2.951 |
| Parakeet (2D comprehension) | 25.262 | 1,034.250 | 0.357 | 1.296 |
| PyTorch (CUDA eager) | 301.613 | — | 0.405 | — |
| PyTorch (CUDA torch.compile) | 16.302 | — | 107.949 | — |
| JAX (CUDA jit) | 26.121 | — | 5.683 | — |
| Numba (parallel) | — | 1,020.074 | — | 1.911 |
| PyTorch (shifted stencil) | — | 16,621.451 | — | 16.861 |
| JAX (jit shifted stencil) | — | 2,263.079 | — | 3.237 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 55.951 | 762.151 | 2.194 | 1.254 |
| Parakeet (online parfor, O(N) mem) | 1,170.372 | 1,177.762 | 1.492 | 1.452 |
| PyTorch (CUDA eager) | 46.594 | — | 0.294 | — |
| PyTorch (CUDA torch.compile) | 16.531 | — | 23.747 | — |
| JAX (CUDA jit) | 12.257 | — | 4.110 | — |
| SciPy (cdist + logsumexp) | — | 22,450.608 | — | 23.114 |
| Numba (parallel online) | — | 1,232.022 | — | 3.332 |
| PyTorch (cdist + logsumexp) | — | 2,695.247 | — | 2.902 |
| JAX (jit + logsumexp) | — | 1,799.931 | — | 2.303 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.536 | 704.727 | 0.293 | 0.969 |
| Parakeet (NumPy vectorized) | 9.662 | 702.042 | 0.504 | 1.191 |
| PyTorch (CUDA eager) | 872.085 | — | 0.873 | — |
| JAX (CUDA jit) | 34.816 | — | 0.177 | — |
| NumPy (vectorized RK4) | — | 33,617.211 | — | 37.169 |
| Numba (parallel) | — | 615.333 | — | 1.192 |
| PyTorch (vectorized RK4) | — | 1,983.454 | — | 3.457 |
| JAX (jit + fori_loop) | — | 4,944.837 | — | 5.345 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,029.453 | 1,044.873 | 1.311 | 1.381 |
| Parakeet (par.value_and_grad) | 74.567 | 3,187.647 | 0.793 | 4.444 |
| Parakeet (closed-form grad) | 74.012 | 3,332.053 | 0.791 | 3.438 |
| PyTorch (CUDA autograd) | 35.007 | — | 0.097 | — |
| JAX (CUDA jit + value_and_grad) | 31.718 | — | 0.432 | — |
| NumPy (vectorized GD) | — | 2,917.467 | — | 3.008 |
| Numba (parallel) | — | 1,105.168 | — | 2.567 |
| PyTorch (autograd GD) | — | 6,032.992 | — | 8.007 |
| JAX (jit + value_and_grad) | — | 4,175.733 | — | 4.623 |
| scikit-learn (L-BFGS solver) | — | 818.565 | — | 0.936 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.173 | 20.367 | 0.340 | 0.625 |
| JAX (sorted segment sum) | 6.691 | — | 0.166 | — |
| Parakeet (comprehension) | — | 19.605 | — | 0.341 |
| Parakeet (loop, 1T) | — | 20.264 | — | 0.326 |
| SciPy (scipy.sparse CSR) | — | 59.912 | — | 0.061 |
| Numba (parallel) | — | 33.359 | — | 1.168 |
| PyTorch (sparse CSR mm) | — | 27.821 | — | 0.057 |
| JAX (jit segment_sum) | — | 156.730 | — | 0.389 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.651 | 2.144 | 0.336 | 0.692 |
| JAX (batched anti-diagonals) | 3.848 | — | 0.134 | — |
| Parakeet (loop, 1T) | — | 29.453 | — | 0.431 |
| Numba (parallel) | — | 2.979 | — | 1.226 |
| NumPy (anti-diagonal batched) | — | 1,146.806 | — | 1.135 |
| PyTorch (anti-diagonal batched) | — | 205.282 | — | 0.203 |
| JAX (vmap + lax.scan) | — | 63.220 | — | 0.455 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 6.463 | 3.475 | 0.393 | 0.360 |
| JAX (jit + lax.scan) | 3.612 | 39.541 | 0.144 | 0.289 |
| NumPy (batched vectorized) | — | 446.678 | — | 0.450 |
| Numba (parallel) | — | 3.374 | — | 2.102 |
| PyTorch (batched vectorized) | — | 68.177 | — | 0.129 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.311 | 11.361 | 0.375 | 2.293 |
| Parakeet (par.map) | 0.296 | — | 0.296 | — |
| Parakeet (comprehension) | 0.289 | 10.806 | 0.270 | 0.216 |
| PyTorch (torch.compile) | 0.140 | — | 3.529 | — |
| PyTorch (eager) | 0.659 | — | 0.069 | — |
| JAX (jit) | 0.355 | — | 0.168 | — |
| Parakeet (par operators) | — | 10.534 | — | 0.237 |
| Parakeet (loop, 1T) | — | 11.987 | — | 0.222 |
| NumPy (broadcast) | — | 161.867 | — | 0.190 |
| Numba (parallel) | — | 4.177 | — | 1.135 |
| Numba (1T) | — | 88.481 | — | 0.371 |
| PyTorch (CPU) | — | 22.542 | — | 0.072 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.214 | — | 0.274 | — |
| Parakeet (comprehension) | 0.215 | 4.213 | 0.281 | 0.244 |
| JAX (jit) | 4.237 | — | 0.115 | — |
| Parakeet (par operators) | — | 4.091 | — | 0.232 |
| Parakeet (loop, 1T) | — | 105.170 | — | 0.330 |
| NumPy (vectorized) | — | 1,231.290 | — | 1.388 |
| Numba (parallel) | — | 7.616 | — | 0.743 |
| Numba (1T) | — | 90.620 | — | 0.337 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.135 | — | 0.261 | — |
| Parakeet (NumPy) | 2.345 | 22.312 | 1.817 | 0.620 |
| Parakeet (comprehension) | 8.524 | 4.099 | 1.855 | 0.327 |
| PyTorch (torch.compile) | 0.483 | — | 1.125 | — |
| JAX (jit) | 0.421 | — | 1.672 | — |
| Parakeet (par operators) | — | 3.112 | — | 0.271 |
| Parakeet (loop, 1T) | — | 69.139 | — | 0.341 |
| NumPy (broadcast) | — | 1,163.847 | — | 1.164 |
| Numba (parallel) | — | 3.607 | — | 0.685 |
| PyTorch (broadcast) | — | 109.924 | — | 0.101 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.966 | 18.567 | 0.515 | 0.483 |
| Parakeet (par.parfor) | 24.390 | — | 0.321 | — |
| Parakeet (comprehension) | 0.770 | 19.026 | 0.330 | 0.422 |
| PyTorch (torch.compile) | 0.283 | — | 3.565 | — |
| JAX (jit) | 2.071 | — | 0.071 | — |
| Parakeet (par operators) | — | 9.721 | — | 0.363 |
| Parakeet (loop, 1T) | — | 66.416 | — | 0.387 |
| NumPy (slicing) | — | 27.847 | — | 0.034 |
| Numba (parallel) | — | 10.074 | — | 0.606 |
| PyTorch (conv2d) | — | 50.472 | — | 0.087 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.510 | — | 0.262 | — |
| JAX (associative_scan) | 0.799 | — | 1.470 | — |
| Parakeet (parallel scan) | — | 15.099 | — | 0.273 |
| Parakeet (SciPy lfilter) | — | 2.827 | — | 0.278 |
| Parakeet (1T) | — | 34.075 | — | 0.243 |
| SciPy (lfilter) | — | 69.008 | — | 0.068 |
| Numba (1T) | — | 23.347 | — | 0.177 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.141 | 15.205 | 0.777 | 0.614 |
| Parakeet (comprehension) | 4.122 | 14.155 | 0.671 | 0.596 |
| PyTorch (torch.compile) | 0.432 | — | 1.802 | — |
| JAX (jit) | 0.868 | — | 0.490 | — |
| Parakeet (loop, 1T) | — | 344.130 | — | 0.808 |
| NumPy (matmul + add.at) | — | 137.405 | — | 0.160 |
| Numba (parallel) | — | 16.886 | — | 3.753 |
| PyTorch (cdist + scatter) | — | 27.702 | — | 0.056 |
| scikit-learn (KMeans, 1 iter) | — | 66.222 | — | 0.117 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.30.2/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.030 | — | 0.457 | — |
| Parakeet (Biotite sequences to score) | 27.571 | 4.830 | 0.599 | 0.662 |
| Parakeet (score-only, multicore) | — | 1.489 | — | 0.396 |
| Parakeet (traceback, multicore) | — | 1.755 | — | 0.667 |
| Parakeet (traceback, 1T) | — | 15.071 | — | 0.599 |
| Biopython (C PairwiseAligner) | — | 17.141 | — | 0.018 |
| Biotite (Cython align_optimal) | — | 26.117 | — | 0.030 |
| parasail (C SIMD) | — | 13.549 | — | 0.014 |
| Numba (parallel) | — | 1.398 | — | 1.385 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.757 | — | 0.567 | — |
| Parakeet (list[str] to result) | 45.211 | 2.284 | 0.564 | 0.290 |
| Parakeet (pandas Arrow strings to result) | 44.994 | 1.657 | 0.365 | 0.293 |
| Parakeet (Myers, multicore) | — | 1.142 | — | 0.638 |
| Parakeet (Myers, 1T) | — | 4.652 | — | 0.250 |
| Parakeet (naive DP, multicore) | — | 4.746 | — | 0.293 |
| edlib (C++ Myers) | — | 7.380 | — | 0.009 |
| rapidfuzz (C++ SIMD) | — | 5.042 | — | 0.005 |
| Numba (parallel) | — | 0.819 | — | 3.038 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.695 | — | 1.486 | — |
| PyTorch (torch.compile float32) | 0.759 | — | 2.717 | — |
| Parakeet (tiled, multicore) | — | 50.571 | — | 3.949 |
| Parakeet (tiled, 1T) | — | 63.278 | — | 0.493 |
| Parakeet (naive loop, 1T) | — | 72.863 | — | 0.292 |
| RDKit (C++ BulkTanimoto) | — | 309.243 | — | 0.324 |
| Numba (parallel) | — | 3.650 | — | 0.903 |
| SciPy (cdist jaccard) | — | 8,018.412 | — | 7.825 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.108 | — | 4.621 | — |
| Parakeet (comprehension) | 1.575 | — | 4.346 | — |
| Parakeet (Biotite atoms to result) | 2.050 | — | 4.377 | — |
| PyTorch (batched SVD) | 1.797 | 9.650 | 0.770 | 0.062 |
| Parakeet (par.map, multicore) | — | 1.661 | — | 3.843 |
| Parakeet (comprehension, multicore) | — | 1.765 | — | 3.884 |
| Parakeet (naive loop, 1T) | — | 16.083 | — | 2.434 |
| NumPy (batched SVD) | — | 28.053 | — | 0.030 |
| Biotite (batched f32) | — | 26.657 | — | 0.028 |
| Parakeet (Biotite structures to result) | — | 2.872 | — | 3.481 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.486 | — | 0.300 | — |
| PyTorch (scatter_add) | 0.862 | — | 0.030 | — |
| Parakeet (scatter, multicore) | — | 18.820 | — | 0.369 |
| Parakeet (scatter, 1T) | — | 18.822 | — | 0.251 |
| Parakeet (naive loop, 1T) | — | 20.896 | — | 0.254 |
| NumPy (6× bincount) | — | 38.588 | — | 0.047 |
| Numba (1T) | — | 9.062 | — | 0.315 |
| Numba (parallel) | — | 83.638 | — | 3.483 |
| PyTorch (scatter) | — | 29.102 | — | 0.027 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.265 | 1.387 | 0.647 | 0.402 |
| Parakeet (par.parfor) | 0.251 | 1.385 | 0.413 | 0.321 |
| Parakeet (NumPy) | 0.484 | 7.374 | 2.170 | 2.034 |
| Parakeet (Biotite atoms to result) | 1.739 | — | 5.456 | — |
| PyTorch (torch.compile) | 0.093 | — | 1.607 | — |
| JAX (jit) | 0.255 | — | 0.384 | — |
| Parakeet (loop, 1T) | — | 10.515 | — | 0.313 |
| NumPy (broadcast) | — | 34.956 | — | 0.039 |
| Biotite (dihedral) | — | 45.194 | — | 0.046 |
| Numba (parallel) | — | 1.589 | — | 1.330 |
| PyTorch (vectorized) | — | 15.588 | — | 0.043 |
| Parakeet (Biotite backbone to result) | — | 8.441 | — | 5.454 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.673 | — | 0.451 | — |
| Parakeet (filter_pairs) | 2.041 | — | 0.371 | — |
| Parakeet (Biotite atoms to result) | 4.085 | 4.146 | 0.446 | 0.359 |
| PyTorch (cdist + nonzero) | 0.893 | — | 0.040 | — |
| Parakeet (cell list, multicore) | — | 1.853 | — | 0.854 |
| Parakeet (filtered comprehension) | — | 2.353 | — | 0.325 |
| Parakeet (par.filter_pairs) | — | 3.406 | — | 0.314 |
| Parakeet (loop, 1T) | — | 16.038 | — | 0.308 |
| SciPy (cKDTree.query_pairs) | — | 6.001 | — | 0.006 |
| Biotite (CellList) | — | 8.059 | — | 0.012 |
| Numba (parallel O(N^2)) | — | 4.886 | — | 1.609 |
| SciPy (cdist full matrix) | — | 107.892 | — | 0.115 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 147.539 | 233.307 | 0.738 | 0.683 |
| Parakeet (FASTQ text pairs to result) | 211.697 | 210.564 | 0.764 | 0.670 |
| Parakeet (read comprehension) | — | 232.976 | — | 0.839 |
| Parakeet (rolling loop, 1T) | — | 620.088 | — | 1.213 |
| Numba (parallel rolling) | — | 547.167 | — | 4.244 |
| Biotite (KmerAlphabet) | — | 6,004.930 | — | 10.594 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.971 | — | 0.842 | — |
| Parakeet (list[str] to result) | 7.641 | 5.402 | 0.266 | 0.215 |
| Parakeet (packed, multicore) | — | 1.768 | — | 0.971 |
| Parakeet (packed, 1T) | — | 9.965 | — | 0.557 |
| Numba (same unitig scoring, parallel) | — | 1.858 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 7.676 | — | 0.870 | — |
| Parakeet (list[str] to abundance) | 43.695 | 70.276 | 0.906 | 1.068 |
| Parakeet (rolling EC + EM, multicore) | — | 11.799 | — | 0.805 |
| Parakeet (k-mer + EM, multicore) | — | 147.358 | — | 0.813 |
| Parakeet (rolling EC + EM, 1T) | — | 91.052 | — | 0.823 |
| salmon quant (C++ CLI, multithreaded) | — | 1,014.691 | — | 0.798 |
| Numba (parallel EC + EM) | — | 76.478 | — | 5.978 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 21.039 | 8.299 | 2.287 | 1.584 |
| Parakeet (par.parfor, 32T) | — | 3.882 | — | 1.834 |
| Parakeet (1T) | — | 25.571 | — | 0.028 |
| Numba (parallel, 32T) | — | 12.181 | — | 14.620 |
| isovar (openvax Python) | — | 16,314.153 | — | 16.901 |
| Python (pure reference) | — | 2,857.101 | — | 2.852 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 1.447 | 2.023 | 0.607 | 0.635 |
| Parakeet (pandas, dense keys) | 2.160 | 4.162 | 0.518 | 1.198 |
| Parakeet (SeriesGroupBy .agg) | 2.159 | 4.013 | 0.369 | 0.818 |
| Parakeet (pandas, dynamic keys) | 10.880 | 33.323 | 0.791 | 1.060 |
| Parakeet (direct pd.DataFrame) | 14.786 | 55.698 | 0.019 | 0.078 |
| pandas (eager) | — | 13.028 | — | 0.020 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 38.145 | 62.252 | 0.766 | 0.902 |
| Parakeet (direct pd.DataFrame) | 42.957 | 70.134 | 0.044 | 0.103 |
| pandas (eager) | — | 17.804 | — | 0.031 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.786 | 15.377 | 0.695 | 1.235 |
| Parakeet (direct pd.DataFrame) | 14.079 | 20.234 | 0.016 | 0.042 |
| pandas (eager) | — | 9.664 | — | 0.031 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.321 | 2.643 | 0.287 | 0.439 |
| Parakeet (direct pd.DataFrame) | 4.334 | 7.809 | 0.008 | 0.009 |
| pandas (eager) | — | 5.420 | — | 0.009 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 6.670 | 2.791 | 0.299 | 0.645 |
| Parakeet (direct pd.Series) | 8.285 | 5.722 | 0.010 | 0.006 |
| pandas (eager) | — | 21.782 | — | 0.041 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 14.899 | 7.796 | 0.547 | 0.772 |
| Parakeet (direct pd.Series) | 15.368 | 10.331 | 0.016 | 0.011 |
| pandas (eager) | — | 29.690 | — | 0.037 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.248 | 2.012 | 0.312 | 0.547 |
| Parakeet (direct pd.Series Arrow) | 1.499 | 2.296 | 0.003 | 0.003 |
| pandas (eager, object str) | — | 19.328 | — | 0.025 |
| pandas (eager, pyarrow str) | — | 19.688 | — | 0.023 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 9.577 | 12.248 | 0.395 | 0.775 |
| Parakeet (direct pd.Series Float64) | 10.167 | 13.659 | 0.013 | 0.012 |
| pandas (eager) | — | 30.976 | — | 0.035 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 1.843 | 4.894 | 0.353 | 0.438 |
| Parakeet (direct pd.DataFrame) | 4.712 | 9.729 | 0.005 | 0.011 |
| pandas (eager) | — | 26.092 | — | 0.033 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 1.133 | 0.623 | 0.198 | 0.269 |
| Python class + NumPy (eager) | — | 1.647 | — | 0.005 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 1.626 | 2.548 | 0.176 | 0.216 |
| Parakeet (Alphabet LUT) | 1.690 | 1.220 | 0.173 | 0.213 |
| Parakeet (loop) | 1.192 | — | 0.189 | — |
| Parakeet (loop, 1T) | — | 0.658 | — | 0.300 |
| NumPy (broadcast) | — | 20.260 | — | 0.022 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 2.587 | 2.487 | 1.123 | 1.304 |
| pandas (eager) | — | 0.474 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 3.745 | 6.111 | 0.254 | 0.381 |
| pandas (eager) | — | 4.760 | — | 0.012 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.247 | 2.578 | 0.284 | 0.517 |
| pandas (eager) | — | 6.400 | — | 0.008 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.643 | 0.705 |
| Parakeet (comprehension) | 0.693 | 0.431 |
| Parakeet (par.* combinators) | 0.727 | 0.442 |
| Parakeet (par.map) | 0.645 | 0.424 |
| Parakeet (for loop) | 0.565 | 0.457 |
| Numba (parallel) | 0.419 | 1.318 |
| Faiss (IndexFlatL2) | 0.085 | 0.004 |
| SciPy (cKDTree) | 9.712 | 0.012 |
| scikit-learn (brute) | 1.421 | 0.026 |
| PyKeOps | 0.096 | 5.731 |
| PyTorch (cdist) | 0.479 | 0.016 |
| NumPy | 16.861 | 0.021 |
| JAX jit (blocked GEMM) | 0.639 | 0.257 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.324 | 0.491 |
| Parakeet (par.nn helpers) | 1.283 | 0.363 |
| Parakeet (comprehension) | 1.010 | 0.318 |
| Parakeet (par.* combinators) | 1.427 | 0.368 |
| Parakeet (for loop) | 3.727 | 0.357 |
| Numba (parallel) | 0.849 | 2.169 |
| PyKeOps | 0.241 | 5.408 |
| SciPy (cdist) | 1.678 | 0.007 |
| PyTorch (cdist) | 0.770 | 0.012 |
| NumPy | 10.033 | 0.013 |
| JAX jit (blocked GEMM) | 2.366 | 0.136 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.767 | 0.004 |
| Parakeet (comprehension) | 1.785 | 0.002 |
| Parakeet (par.* combinators) | 1.793 | 0.002 |
| Parakeet (par.map) | 1.695 | 0.002 |
| Parakeet (for loop) | 1.600 | 0.002 |
| Numba (parallel) | 4.605 | 0.004 |
| Faiss (IndexFlatL2) | 1.330 | 0.009 |
| SciPy (cKDTree) | 13.275 | 0.021 |
| scikit-learn (brute) | 18.525 | 0.023 |
| PyKeOps | 2.288 | 0.008 |
| PyTorch (cdist) | 2.023 | 0.028 |
| NumPy | 338.990 | 0.330 |
| JAX jit (blocked GEMM) | 6.492 | 0.132 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 5.490 | 0.008 |
| Parakeet (par.nn helpers) | 4.774 | 0.006 |
| Parakeet (comprehension) | 3.797 | 0.005 |
| Parakeet (par.* combinators) | 4.743 | 0.005 |
| Parakeet (for loop) | 22.919 | 0.019 |
| Numba (parallel) | 6.235 | 0.007 |
| PyKeOps | 4.426 | 0.007 |
| SciPy (cdist) | 97.097 | 0.101 |
| PyTorch (cdist) | 28.155 | 0.132 |
| NumPy | 383.674 | 0.395 |
| JAX jit (blocked GEMM) | 13.002 | 0.163 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.426 | 0.372 |
| Parakeet (par.nn helpers) | 2.707 | 0.343 |
| Parakeet (par.* combinators) | 12.409 | 1.091 |
| PyTorch SDPA | 0.443 | 0.008 |
| NumPy | 7.812 | 0.047 |
| JAX jit (causal SDPA) | 4.175 | 0.119 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.153 | 0.309 |
| Parakeet (par.nn helpers) | 2.181 | 0.313 |
| Parakeet (par.* combinators) | 23.540 | 0.297 |
| PyTorch (cross_entropy) | 0.555 | 0.005 |
| NumPy | 3.697 | 0.012 |
| JAX jit (blocked logsumexp) | 4.435 | 0.184 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.812 | 0.316 |
| Parakeet (comprehension) | 0.743 | 0.322 |
| Parakeet (NumPy broadcast) | 0.743 | 0.295 |
| Parakeet (for loop) | 0.762 | 0.289 |
| Numba (parallel) | 0.827 | 3.371 |
| Numba (serial) | 0.355 | 0.434 |
| PyTorch (scatter_add) | 0.732 | 0.001 |
| NumPy | 0.840 | 0.001 |
| JAX jit (segment sum) | 1.186 | 0.120 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.30.2 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`03ff9e0a8889`](https://github.com/iskandr/parakeet/commit/03ff9e0a8889deb149f835a567d8e18107cde4f1).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-tESquQbQcwLBfolAUQtjTK) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-4adGRCzvqkyDoGwjGfOzEg) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-Y65yySBssOFwrjxoMpaNAK) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-JqmOpUGxU0ISjZvEauHz3f) · [local_containers](https://modal.com/apps/iskandr/main/ap-1MeLDxFwZv6PFsdOJD9RtV) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-YdrQxgzuOx929DZ7RPpPL8) · [index_networks](https://modal.com/apps/iskandr/main/ap-Agy3Gj7GB8FwYMh7wNxXuP) · [isovar](https://modal.com/apps/iskandr/main/ap-HGq75DpMZLp0pZvuH5E4gn) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-G84EYzttiuxugkpC3TTwiq) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-bx8AaVLOKwZytQj1uQZIcW) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-RIz5cGU5vnG4RwOlVh6gTY) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-lop5GvvA139LDLjGxOD8u0) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-Ytm6agbl0PhJcenmjT6PIX) · [pandas](https://modal.com/apps/iskandr/main/ap-jEkIIHFgVJS0xnjl3arbbj) · [torch_interop](https://modal.com/apps/iskandr/main/ap-YgNDPu45bnoHXanqn4dpvK) · [nanogpt](https://modal.com/apps/iskandr/main/ap-rzhZzd8Xpla6s0kBc9Hlgo) · [trees](https://modal.com/apps/iskandr/main/ap-5GhIWmnDRXx2qdkG8lLxxU) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-NXTUQaqT17OiYbngLTouki)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-lhX1NkOdMR2WXMYWL4xB5Y) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-MSN3VGTdKojgN54TEq1c3L) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-y23adxLKJhGwhkbBGT6Quu) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-ojHQ895rdIQis7mEbUR0N9) · [local_containers](https://modal.com/apps/iskandr/main/ap-MvyO1XXFNFHuwnXmHE19iZ) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-JJqcYk7ICqAr678A5MbH3i) · [index_networks](https://modal.com/apps/iskandr/main/ap-HEAY4QEp6kYxeKcEj39TBQ) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-qvfhqk4Czz2UMFaHgR85hq) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-vdvEtKlwQH1BGpipqrj5PW) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-HqsJk8oFLFvOPDTrXvS3Zd) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-Dnozqq6etfD6YAwLqEtEdb) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-ZeBNsPkYDPsjlCOyfAd3v8) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-9h61oMS33MrYBDMcyzSIkQ) · [torch_interop](https://modal.com/apps/iskandr/main/ap-FcWyex8raiDRQMBreWbC8H) · [nanogpt](https://modal.com/apps/iskandr/main/ap-3kyqXK2iSuLLTsgb3IhexK) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-OoFo6G0zHbyAuPbAyIw5uB)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.30.2/benchmarks)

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

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 1,024)

![Four matrix factors and one vector (width 1,024)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.196 | 0.669 | 0.696 | 0.509 |
| Parakeet (source order) | 213.663 | 10.600 | 1.065 | 0.226 |
| JAX jit (factored) | 0.180 | 0.686 | 0.179 | 0.175 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.189 | 0.682 | 0.476 | 0.205 |
| Parakeet (source order) | 0.725 | 0.447 | 0.379 | 0.185 |
| JAX jit (factored) | 0.177 | 0.246 | 0.140 | 0.095 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.142 | 0.675 | 0.473 | 0.284 |
| Parakeet (source order) | 0.823 | 1.113 | 0.435 | 0.228 |
| JAX jit (factored) | 0.181 | 0.616 | 0.113 | 0.074 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.265 | 1.575 | 0.637 | 0.210 |
| Parakeet (separate projections) | 0.303 | 1.417 | 0.601 | 0.010 |
| JAX jit (factored) | 0.231 | 3.307 | 3.362 | 0.072 |

### Two projected moments (31 × 127 × 129)

![Two projected moments (31 × 127 × 129)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (PTX) | 0.155 | — | 0.254 | — |
| Parakeet (NVRTC) | 0.150 | — | 0.081 | — |
| JAX jit | 0.184 | 1.645 | 0.080 | 0.021 |
| Parakeet (CPU) | — | 0.287 | — | 0.259 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.379 | 2.239 | 0.715 | 0.486 |
| JAX jit (sorted segment reductions) | 0.573 | 4.463 | 0.426 | 0.354 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.932 | 2.223 | 0.396 | 0.222 |
| JAX jit (rolling hyperplane JVP) | 3.446 | 7.561 | 0.162 | 0.306 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.716 | 1.389 | 0.479 | 0.528 |
| JAX jit (rolling hyperplanes) | 3.515 | 3.706 | 0.277 | 0.471 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 1.015 | 1.514 | 0.420 | 0.529 |
| Parakeet (Arrow input) | 5.269 | 5.215 | 0.275 | 0.223 |
| pandas Categorical | — | 0.049 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.213 | 0.996 | 0.223 | 0.182 |
| JAX jit (static dictionary) | 0.144 | 0.421 | 0.127 | 0.105 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.290 | 1.177 | 0.354 | 0.489 |
| JAX jit (packed gather) | 0.295 | 0.841 | 0.132 | 0.140 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.407 | 14.183 | 0.003 | 0.532 |
| PyTorch eager | 0.214 | 3.236 | 0.001 | 0.002 |
| torch.compile | 0.232 | 0.541 | 0.999 | 2.172 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 10.438 | 381.347 | 12.883 | 17.531 |
| PyTorch eager | 3.363 | 32.487 | 0.005 | 0.110 |
| torch.compile | 1.559 | 15.695 | 7.073 | 6.792 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 8.640 | 1.857 | 1.333 | 0.572 |
| PyTorch eager | 0.040 | 0.477 | 0.111 | 0.029 |
| torch.compile | 0.059 | 1.916 | 3.464 | 17.029 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.468 | 2.468 | 1.789 | 0.854 |
| xarray with CuPy | 0.404 | — | 0.293 | — |
| xarray with NumPy | — | 3.704 | — | 0.010 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.906 | 3.204 | 0.538 | 1.274 |
| xarray with CuPy | 0.659 | — | 0.105 | — |
| xarray with NumPy | — | 11.130 | — | 0.024 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.400 | 2.526 | 0.539 | 0.360 |
| CuPy sparse | 0.577 | — | 11.090 | — |
| SciPy sparse | — | 7.087 | — | 0.013 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.594 | 1.956 | 0.569 | 0.367 |
| CuPy | 1.730 | — | 7.085 | — |
| Parakeet (Arrow batch to result) | 2.401 | 3.166 | 0.003 | 0.004 |
| NumPy | — | 0.557 | — | 0.002 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 7.398 | 16.097 | 2.411 | 0.901 |
| CuPy | 0.926 | — | 6.123 | — |
| NumPy | — | 3.795 | — | 0.011 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.091 | 1.018 | 1.964 | 0.966 |
| CuPy | 1.240 | — | 8.841 | — |
| NumPy | — | 8.914 | — | 0.009 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.633 | 1.222 | 1.404 | 0.638 |
| CuPy | 0.663 | — | 1.505 | — |
| NumPy | — | 0.739 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.463 | 0.933 | 1.983 | 0.471 |
| CuPy | 0.433 | — | 0.446 | — |
| NumPy | — | 0.559 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.716 | 1.789 | 1.238 | 0.742 |
| CuPy | 1.191 | — | 0.131 | — |
| NumPy | — | 1.352 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.429 | 0.814 | 0.435 | 0.278 |
| CuPy | 0.166 | — | 0.538 | — |
| NumPy | — | 0.412 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.472 | 0.382 | 0.306 | 0.184 |
| RDKit bulk (CPU) | 0.036 | 0.039 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 14.015 | 9.916 | 0.014 | 0.011 |
| RDKit parse and bulk (CPU) | 7.681 | 6.779 | 0.008 | 0.007 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.30.2/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.323 | 1.252 | 0.541 | 0.595 |
| JAX ragged_dot | 0.364 | 6.198 | 3.232 | 0.219 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.258 | 0.769 | 0.246 | 0.256 |
| CuPy | 0.414 | — | 4.947 | — |
| NumPy | — | 1.705 | — | 0.005 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.274 | 0.477 | 0.235 | 0.203 |
| CuPy | 0.283 | — | 0.187 | — |
| NumPy | — | 0.993 | — | 0.002 |

<!-- end measurements -->
