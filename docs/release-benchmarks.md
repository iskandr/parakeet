# Release benchmarks

<a id="overview"></a>

Parakeet v1.30.1 was measured on a physical NVIDIA A100 and a 32-core CPU allocation using runplz on Modal. The two hardware tiers use matched inputs for the cross-device comparisons. Bars show median warmed latency and dots show individual measurements. Tables also give the first-call time when recorded. [Release](https://github.com/iskandr/parakeet/releases/tag/v1.30.1) · [A100 measurements](assets/suite-a100.json) · [32-core measurements](assets/suite-cpu32.json)

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Each query returns the index of its nearest reference by squared Euclidean distance. Materializing all pairwise feature differences at the suite shape would require 309 GB. Faiss uses an exact flat L2 index. The blocked JAX comparison computes the distance scores in query blocks of 128 using a matrix product and reference norms. The shared-expression JAX comparison compiles the broadcasted distance formula.

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/release_comparison.py#L534)

<!-- measurements nn -->

24,576 × 32 · 98,304 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 29.686 | 396.198 | 0.664 | 0.958 |
| Parakeet (comprehension) | 29.538 | 404.813 | 0.587 | 0.716 |
| Parakeet (par.* combinators) | 31.687 | 407.509 | 0.584 | 0.723 |
| Parakeet (par.map) | 29.671 | 396.115 | 0.233 | 0.783 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 42.042 | — | 0.213 | — |
| torch.compile | 18.953 | — | 5.336 | — |
| torch.compile (broadcast) | 78.167 | — | 6.813 | — |
| JAX jit | 130.783 | — | 0.311 | — |
| JAX jit (blocked GEMM) | 24.865 | 563.528 | 1.905 | 0.805 |
| Faiss (IndexFlatL2) | 17.349 | 156.309 | 0.091 | 0.152 |
| PyKeOps | 42.720 | 1,181.951 | 0.147 | 5.464 |
| Numba (parallel) | — | 1,635.576 | — | 2.628 |
| SciPy (cKDTree) | — | 3,541.709 | — | 4.127 |
| scikit-learn (brute) | — | 7,767.484 | — | 8.288 |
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
| Parakeet (NumPy style) · untiled | 6.441 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.143 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 6.456 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.158 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 25.347 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.206 | — | 768.0 | 16.0 |
| Parakeet (combinators) · untiled | 25.375 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.215 | — | 768.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 100.985 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.443 | — | 3,072.0 | 16.0 |
| Parakeet (combinators) · untiled | 100.989 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.444 | — | 3,072.0 | 16.0 |

<!-- end measurements -->

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

Each query returns a weighted average over the training targets. The CUDA implementation can stream the normalized weights, including when the input program constructs the scores in a comprehension. At the suite shape the comprehension launched one CUDA kernel per call. Its maximum absolute error on the checked outputs was `1.03e-5`.

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/release_comparison.py#L534)

<!-- measurements rbf -->

24,576 × 32 · 98,304 × 32 · 98,304 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 68.098 | 1,784.846 | 1.876 | 2.133 |
| Parakeet (par.nn helpers) | 68.143 | 1,764.585 | 0.333 | 2.033 |
| Parakeet (comprehension) | 68.292 | 1,620.069 | 1.001 | 1.879 |
| Parakeet (par.* combinators) | 68.110 | 1,760.599 | 0.335 | 2.073 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 89.543 | — | 0.093 | — |
| torch.compile | 36.930 | — | 3.745 | — |
| torch.compile (broadcast) | 96.950 | — | 3.027 | — |
| JAX jit | 150.152 | — | 7.142 | — |
| JAX jit (blocked GEMM) | 50.258 | 5,241.912 | 1.552 | 5.445 |
| PyKeOps | 46.527 | 2,421.831 | 0.136 | 6.589 |
| Numba (parallel) | — | 2,645.900 | — | 3.831 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 3. Causal self-attention {#causal-self-attention}

Each position attends to the current and earlier positions within its head. The nested-map and NumPy implementations use the same online softmax reduction on CUDA. The nested-map implementation launched three kernels per call. Its maximum absolute error on the checked outputs was `1.22e-4`.

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/release_comparison.py#L534)

<!-- measurements causal -->

8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64 · 8 × 16 × 4,096 × 64

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 27.769 | 2,680.227 | 2.317 | 3.159 |
| Parakeet (par.nn helpers) | 27.868 | 2,857.731 | 0.347 | 3.331 |
| Parakeet (par.* combinators) | 46.768 | 5,359.996 | 2.904 | 5.499 |
| CuPy | 124.821 | — | 5.007 | — |
| PyTorch SDPA | 13.713 | 169.326 | 0.065 | 0.250 |
| torch.compile | 14.046 | — | 0.107 | — |
| JAX jit | 23.415 | — | 3.398 | — |
| JAX jit (causal SDPA) | 23.230 | 2,265.621 | 0.490 | 2.332 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

The histogram test bins gradients and Hessians, scans the bins and selects a split. Both devices train a depth-six tree on balanced and skewed inputs. The Parakeet builders start with host arrays of integer bins and return a tree to the host. XGBoost starts with a prepared training matrix on the selected device. An independent traversal verifies the fitted weight at each Parakeet leaf against the sum of the targets assigned to it. Each library tree must improve mean squared error over a constant predictor.

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/tree_models.py#L65)

<!-- measurements split,trees -->

40,000,000 · 40,000,000 · 40,000,000

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.* combinators) | 11.577 | 6.624 | 0.415 | 0.375 |
| Parakeet (comprehension) | 11.581 | 6.673 | 0.368 | 0.251 |
| Parakeet (NumPy broadcast) | 11.580 | 6.616 | 0.271 | 0.243 |
| Parakeet (for loop) | 11.579 | 6.636 | 0.306 | 0.237 |
| CuPy | 22.716 | — | 0.855 | — |
| PyTorch (scatter_add) | 22.728 | 117.534 | 0.057 | 0.117 |
| torch.compile | 11.386 | — | 0.821 | — |
| JAX jit | 12.140 | — | 0.149 | — |
| JAX jit (segment sum) | 21.410 | 82.645 | 0.139 | 0.159 |
| Numba (parallel) | — | 8.509 | — | 1.640 |
| Numba (serial) | — | 60.888 | — | 0.619 |
| NumPy | — | 196.890 | — | 0.202 |

### Single-tree training on balanced data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 90.735 | — | 1.429 | — |
| Parakeet (BFS->DFS, CUDA) | 90.509 | — | 1.296 | — |
| XGBoost (CUDA hist, 1 tree) | 4.438 | — | 0.059 | — |
| Parakeet (pure BFS, 1T) | — | 14.578 | — | 0.718 |
| Parakeet (pure BFS, multicore) | — | 9.165 | — | 0.774 |
| Parakeet (BFS->DFS, 1T) | — | 13.664 | — | 0.875 |
| Parakeet (BFS->DFS, multicore) | — | 8.719 | — | 0.942 |
| scikit-learn (HistGB) | — | 59.167 | — | 0.091 |
| LightGBM (1 tree) | — | 3.918 | — | 0.031 |
| XGBoost (hist, 1 tree) | — | 2.328 | — | 0.013 |

### Single-tree training on skewed data

50,000 rows × 16 features, maximum depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS, CUDA) | 50.809 | — | 0.052 | — |
| Parakeet (BFS->DFS, CUDA) | 50.684 | — | 0.051 | — |
| XGBoost (CUDA hist, 1 tree) | 4.851 | — | 0.005 | — |
| Parakeet (pure BFS, 1T) | — | 6.125 | — | 0.007 |
| Parakeet (pure BFS, multicore) | — | 4.186 | — | 0.005 |
| Parakeet (BFS->DFS, 1T) | — | 6.097 | — | 0.006 |
| Parakeet (BFS->DFS, multicore) | — | 4.173 | — | 0.005 |
| scikit-learn (HistGB) | — | 51.938 | — | 0.075 |
| LightGBM (1 tree) | — | 4.861 | — | 0.021 |
| XGBoost (hist, 1 tree) | — | 2.237 | — | 0.034 |

<!-- end measurements -->

## 5. Linear cross-entropy {#linear-cross-entropy}

The loss combines a linear projection, log-sum-exp reduction and target-class lookup. A dense float32 logit matrix at this shape occupies 4.3 GB. The mapped form tiles its private row workspace on CUDA and checks the gathered class indices inside each tile. In the v1.28.4 measurement this form launched 625 kernels for the published A100 shape.

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/release_comparison.py#L534)

<!-- measurements cce -->

16,384 × 512 · 512 × 65,536 · 16,384

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy broadcast) | 37.929 | 7,453.545 | 1.433 | 7.971 |
| Parakeet (par.nn helpers) | 37.746 | 6,831.687 | 0.240 | 7.488 |
| Parakeet (par.* combinators) | 91.188 | 174,429.022 | 1.436 | 172.825 |
| CuPy | 76.169 | — | 0.597 | — |
| PyTorch (cross_entropy) | 20.509 | 489.983 | 0.021 | 0.607 |
| torch.compile | 13.580 | — | 1.646 | — |
| JAX jit | 15.947 | — | 4.673 | — |
| JAX jit (blocked logsumexp) | 22.681 | 1,107.829 | 1.234 | 1.591 |
| NumPy | — | Memory limit | — | — |

<!-- end measurements -->

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

Each timed step includes the forward pass, backward pass and Adam update. The tuned TF32 comparison uses the same model, initialization, minibatches and optimizer settings on a physical A100. Tuned JAX combines the Q/K/V projections, uses causal attention and donates optimizer buffers. Parakeet's training step uses the Index transformations, an affine contraction backend and packed parameter updates.

| Model | Parakeet median (ms) | Tuned JAX median (ms) | IQR, Parakeet / JAX (ms) | Parakeet launches, v1.28.16 → current | First-step update RMS vs. tuned JAX |
|---|---:|---:|---:|---:|---:|
| Small | 0.872 | 1.345 | 0.010 / 0.112 | 96 → 87 | 6.69e-05 |
| Medium | 3.581 | 4.211 | 0.007 / 0.250 | 178 → 149 | 6.62e-05 |
| Large | 14.454 | 15.733 | 0.126 / 0.307 | 307 → 193 | 5.59e-05 |

Every parameter gradient and applied update is checked on the first minibatch, against eager PyTorch FP32 and directly between the two tuned TF32 arms. The raw JSON includes per-parameter residuals and coordinates where a near-zero gradient makes the first Adam update sensitive to rounding. The checks use a whole-model RMS bound and propagate the permitted gradient error through Adam. Later losses are recorded separately. The Parakeet count includes generated kernels and vendor kernels observed by the CUDA profiler.

Two earlier v1.29.0 candidates missed the same-run training speed criterion, once at medium and once at large. The full step distributions are important for interpreting the smaller margins. The PyTorch compiled comparisons reset the compiler between arms and require a full forward graph.

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/nanogpt_bench.py#L369)

<!-- measurements nanogpt -->

### nanoGPT training · small B16 T64 C128 L2

![nanoGPT training · small B16 T64 C128 L2](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 6.062 | 39.274 | 0.490 | 0.151 | 0 | 0 | — |
| Parakeet functional FP32 | 4.166 | 38.183 | 11.227 | 11.210 | 7.2e-08 | 9.9e-08 | 76 |
| Parakeet functional TF32 | 3.244 | — | 16.133 | — | 7.6e-05 | — | 90 |
| Parakeet packed TF32 | 7.143 | — | 6.643 | — | 7.1e-05 | — | 124 |
| Parakeet resident TF32 | 0.956 | — | 10.436 | — | 7.2e-05 | — | 89 |
| Parakeet tuned TF32 | 0.872 | — | 7.549 | — | 7.4e-05 | — | 87 |
| Parakeet nn.Module TF32 | 4.371 | — | 15.398 | — | 7.7e-05 | — | 106 |
| torch.compile FP32 | 2.925 | 17.705 | 12.018 | 27.947 | 5.8e-08 | 1e-07 | — |
| torch.compile TF32 | 2.985 | — | 4.449 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 3.633 | — | 8.131 | — | 7e-05 | — | — |
| JAX jit FP32 | 1.986 | 37.687 | 37.266 | 1.824 | 1.2e-07 | 1.3e-07 | — |
| JAX jit TF32 | 1.645 | — | 12.135 | — | 7.1e-05 | — | — |
| JAX tuned (QKV + SDPA) FP32 | 1.889 | 36.739 | 8.950 | 0.872 | 1.2e-07 | 1.4e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 1.345 | — | 6.319 | — | 7.1e-05 | — | — |
| Parakeet nn.Module FP32 | — | 46.092 | — | 11.926 | — | 9.7e-08 | — |

### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 15.832 | 220.829 | 0.025 | 0.595 | 0 | 0 | — |
| Parakeet functional FP32 | 23.966 | 398.858 | 18.421 | 27.772 | 2.2e-07 | 1.8e-07 | 137 |
| Parakeet functional TF32 | 8.607 | — | 16.177 | — | 7.8e-05 | — | 161 |
| Parakeet packed TF32 | 48.777 | — | 10.171 | — | 7.9e-05 | — | 218 |
| Parakeet resident TF32 | 4.772 | — | 26.088 | — | 7.6e-05 (1 outlier leaf) | — | 162 |
| Parakeet tuned TF32 | 3.581 | — | 17.194 | — | 7.8e-05 (1 outlier leaf) | — | 149 |
| Parakeet nn.Module TF32 | 8.912 | — | 21.148 | — | 7.8e-05 | — | 191 |
| torch.compile FP32 | 8.311 | 141.560 | 9.304 | 12.983 | 1.6e-07 | 1.6e-07 | — |
| torch.compile TF32 | 4.617 | — | 7.179 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 4.944 | — | 7.887 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 9.534 | 255.744 | 53.724 | 1.309 | 1.7e-07 | 2e-07 | — |
| JAX jit TF32 | 5.961 | — | 16.868 | — | 7.7e-05 (1 outlier leaf) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 8.242 | 250.581 | 14.774 | 1.191 | 1.7e-07 | 2.1e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 4.211 | — | 6.460 | — | 7.7e-05 (1 outlier leaf) | — | — |
| Parakeet nn.Module FP32 | — | 329.513 | — | 28.528 | — | 2e-07 | — |

### nanoGPT training · large B32 T256 C384 L6

![nanoGPT training · large B32 T256 C384 L6](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 53.300 | 1,243.761 | 0.054 | 1.660 | 0 | 0 | — |
| Parakeet functional FP32 | 102.857 | 1,678.658 | 38.337 | 52.172 | 2.5e-07 | 1.2e-07 | 198 |
| Parakeet functional TF32 | 23.746 | — | 32.345 | — | 8.1e-05 (5 outlier leaves) | — | 198 |
| Parakeet packed TF32 | 151.503 | — | 19.288 | — | 8.1e-05 (5 outlier leaves) | — | 316 |
| Parakeet resident TF32 | 23.805 | — | 49.697 | — | 7.7e-05 (5 outlier leaves) | — | 202 |
| Parakeet tuned TF32 | 14.454 | — | 32.844 | — | 8.1e-05 (5 outlier leaves) | — | 193 |
| Parakeet nn.Module TF32 | 27.695 | — | 43.855 | — | 8.1e-05 (4 outlier leaves) | — | 242 |
| torch.compile FP32 | 44.427 | 648.147 | 13.389 | 19.251 | 1.8e-07 | 1.1e-07 | — |
| torch.compile TF32 | 14.802 | — | 10.021 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 13.992 | — | 8.961 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.905 | 1,180.990 | 48.443 | 2.635 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 16.534 | — | 17.540 | — | 8.1e-05 (4 outlier leaves) | — | — |
| JAX tuned (QKV + SDPA) FP32 | 43.270 | 1,122.890 | 16.506 | 2.533 | 2e-07 | 1.5e-07 | — |
| JAX tuned (QKV + SDPA) TF32 | 15.733 | — | 7.618 | — | 8.1e-05 (4 outlier leaves) | — | — |
| Parakeet nn.Module FP32 | — | 1,624.179 | — | 57.852 | — | 1.3e-07 | — |

<!-- end measurements -->

### CUDA compiler backends {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/v1.30.1/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/nanogpt_bench.py#L270)

The left panel measures the first step with a fresh compiler cache. The right panel measures warmed steps on the same inputs.

<!-- measurements cuda_compilers -->

#### nanoGPT training · med B32 T128 C256 L4

![nanoGPT training · med B32 T128 C256 L4](assets/bench-a100-compilers-med.svg)

| Implementation | A100 median (ms) | A100 first call (s) |
|---|---:|---:|
| PyTorch eager FP32 | 13.029 | 0.633 |
| Parakeet TF32 PTX | 8.495 | 30.939 |
| Parakeet TF32 NVRTC | 7.683 | 28.012 |
| Parakeet TF32 nvcc | 7.787 | 27.950 |
| torch.compile FP32 | 9.337 | 13.645 |
| torch.compile TF32 | 5.827 | 7.813 |
| torch.compile SDPA TF32 | 5.456 | 8.087 |
| JAX jit FP32 | 11.213 | 53.241 |
| JAX jit TF32 | 5.534 | 18.172 |
| JAX tuned (QKV + SDPA) FP32 | 9.972 | 15.945 |
| JAX tuned (QKV + SDPA) TF32 | 4.994 | 6.909 |

<!-- end measurements -->

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Each output pixel combines a spatial neighborhood with intensity-dependent weights.

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/diverse_suite.py#L270)

<!-- measurements bilateral -->

### 2D Bilateral Filter (6,144 × 6,144, 13×13)

![2D Bilateral Filter (6,144 × 6,144, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 36.315 | 1,461.266 | 0.559 | 3.259 |
| Parakeet (2D comprehension) | 25.486 | 1,082.807 | 0.412 | 1.522 |
| PyTorch (CUDA eager) | 301.550 | — | 0.410 | — |
| PyTorch (CUDA torch.compile) | 16.220 | — | 104.064 | — |
| JAX (CUDA jit) | 25.641 | — | 6.775 | — |
| Numba (parallel) | — | 1,103.248 | — | 2.076 |
| PyTorch (shifted stencil) | — | 17,983.921 | — | 17.429 |
| JAX (jit shifted stencil) | — | 2,590.675 | — | 3.493 |

<!-- end measurements -->

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

The precomputed variants reuse a cost matrix across iterations. Online variants recompute costs during the marginal reductions.

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/diverse_suite.py#L436)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)

![Sinkhorn Optimal Transport (4,096 × 4,096, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy precomputed C) | 51.063 | 822.958 | 1.942 | 1.429 |
| Parakeet (online parfor, O(N) mem) | 1,168.972 | 1,377.574 | 1.488 | 1.615 |
| PyTorch (CUDA eager) | 46.786 | — | 0.303 | — |
| PyTorch (CUDA torch.compile) | 16.321 | — | 25.919 | — |
| JAX (CUDA jit) | 12.514 | — | 3.166 | — |
| SciPy (cdist + logsumexp) | — | 24,872.110 | — | 25.316 |
| Numba (parallel online) | — | 1,292.576 | — | 3.539 |
| PyTorch (cdist + logsumexp) | — | 2,869.907 | — | 3.297 |
| JAX (jit + logsumexp) | — | 1,713.960 | — | 1.732 |

<!-- end measurements -->

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

This benchmark integrates 2 million trajectories for 500 fourth-order Runge–Kutta steps. Parakeet moves the time loop inside the independent trajectory map so each lane carries its own state in registers. In v1.28.2, the NumPy expression and explicit parallel loop finished within 1% of each other on both machines.

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/diverse_suite.py#L1011)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (2,000,000 × 500)

![Batched RK4 Lorenz ODE (2,000,000 × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 12.043 | 656.423 | 0.319 | 0.869 |
| Parakeet (NumPy vectorized) | 9.664 | 674.162 | 0.542 | 1.103 |
| PyTorch (CUDA eager) | 869.105 | — | 0.870 | — |
| JAX (CUDA jit) | 34.844 | — | 0.195 | — |
| NumPy (vectorized RK4) | — | 39,987.399 | — | 47.951 |
| Numba (parallel) | — | 620.959 | — | 1.238 |
| PyTorch (vectorized RK4) | — | 11,372.355 | — | 10.800 |
| JAX (jit + fori_loop) | — | 5,019.448 | — | 5.149 |

<!-- end measurements -->

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

Gradient-descent implementations run 50 full-batch steps. The scikit-learn comparator fits the model with L-BFGS to its convergence criterion.

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/diverse_suite.py#L589)

<!-- measurements logreg -->

### L2 Logistic Regression (250,000 × 256, 50 steps)

![L2 Logistic Regression (250,000 × 256, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused 1-pass parfor) | 1,727.514 | 1,087.247 | 1.651 | 1.421 |
| Parakeet (par.value_and_grad) | 78.171 | 3,173.132 | 0.823 | 3.684 |
| Parakeet (closed-form grad) | 75.632 | 2,779.021 | 0.826 | 3.374 |
| PyTorch (CUDA autograd) | 35.839 | — | 0.111 | — |
| JAX (CUDA jit + value_and_grad) | 31.476 | — | 0.441 | — |
| NumPy (vectorized GD) | — | 2,568.763 | — | 2.421 |
| Numba (parallel) | — | 1,019.732 | — | 2.410 |
| PyTorch (autograd GD) | — | 6,183.046 | — | 6.358 |
| JAX (jit + value_and_grad) | — | 5,062.429 | — | 5.518 |
| scikit-learn (L-BFGS solver) | — | 567.298 | — | 0.626 |

<!-- end measurements -->

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

Both hardware tiers run sparse PageRank, batched dynamic time warping and Viterbi decoding on the same inputs. CUDA timings include the complete computation. The Viterbi check compares every traceback state and the final scores. The A100 JAX comparators use sorted segment sums, batched anti-diagonals and forward/reverse scans, respectively.

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/diverse_algorithms.py#L422) · Comparators [CPU suite](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/diverse_suite.py#L138) and [GPU suite](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100,000 nodes, 2,000,000 edges)

![Sparse graph PageRank (100,000 nodes, 2,000,000 edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 3.510 | 28.559 | 0.374 | 0.815 |
| JAX (sorted segment sum) | 6.621 | — | 0.175 | — |
| Parakeet (comprehension) | — | 23.505 | — | 0.406 |
| Parakeet (loop, 1T) | — | 24.538 | — | 0.376 |
| SciPy (scipy.sparse CSR) | — | 64.832 | — | 0.065 |
| Numba (parallel) | — | 35.044 | — | 1.252 |
| PyTorch (sparse CSR mm) | — | 33.007 | — | 0.084 |
| JAX (jit segment_sum) | — | 167.380 | — | 0.459 |

### Batched Dynamic Time Warping (1,000 × 128)

![Batched Dynamic Time Warping (1,000 × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 9.606 | 2.033 | 0.347 | 0.450 |
| JAX (batched anti-diagonals) | 4.763 | — | 0.153 | — |
| Parakeet (loop, 1T) | — | 29.050 | — | 0.266 |
| Numba (parallel) | — | 2.932 | — | 1.157 |
| NumPy (anti-diagonal batched) | — | 1,073.983 | — | 1.087 |
| PyTorch (anti-diagonal batched) | — | 170.555 | — | 0.161 |
| JAX (vmap + lax.scan) | — | 60.033 | — | 0.417 |

### Batched HMM Viterbi (2,000 × 128 × 16)

![Batched HMM Viterbi (2,000 × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 5.869 | 3.285 | 0.402 | 0.306 |
| JAX (jit + lax.scan) | 3.862 | 41.003 | 0.169 | 0.258 |
| NumPy (batched vectorized) | — | 389.276 | — | 0.411 |
| Numba (parallel) | — | 3.499 | — | 1.797 |
| PyTorch (batched vectorized) | — | 91.541 | — | 0.081 |

<!-- end measurements -->

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

The six workloads cover elementwise pricing, escape-time iteration, all-pairs forces, a stencil, an associative scan and centroid assignment.

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/scientific_suite.py#L384)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (2,000,000 float64)

![Black-Scholes Option Pricing (2,000,000 float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.315 | 5.149 | 0.389 | 1.860 |
| Parakeet (par.map) | 0.318 | — | 0.331 | — |
| Parakeet (comprehension) | 0.300 | 5.044 | 0.278 | 0.182 |
| PyTorch (torch.compile) | 0.142 | — | 3.730 | — |
| PyTorch (eager) | 0.686 | — | 0.079 | — |
| JAX (jit) | 0.406 | — | 0.205 | — |
| Parakeet (par operators) | — | 5.106 | — | 0.194 |
| Parakeet (loop, 1T) | — | 5.306 | — | 0.183 |
| NumPy (broadcast) | — | 200.945 | — | 0.218 |
| Numba (parallel) | — | 3.086 | — | 0.879 |
| Numba (1T) | — | 82.463 | — | 0.305 |
| PyTorch (CPU) | — | 16.529 | — | 0.042 |

### Mandelbrot Set (1,024 × 1,024, 100 iters)

![Mandelbrot Set (1,024 × 1,024, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.allpairs) | 0.221 | — | 0.271 | — |
| Parakeet (comprehension) | 0.228 | 3.966 | 0.296 | 0.180 |
| JAX (jit) | 4.488 | — | 0.161 | — |
| Parakeet (par operators) | — | 3.942 | — | 0.194 |
| Parakeet (loop, 1T) | — | 104.071 | — | 0.256 |
| NumPy (vectorized) | — | 1,480.519 | — | 1.616 |
| Numba (parallel) | — | 7.512 | — | 0.499 |
| Numba (1T) | — | 97.961 | — | 0.280 |

### Direct N-Body Force (4,096 Bodies, 16.8M Pairs)

![Direct N-Body Force (4,096 Bodies, 16.8M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.parfor) | 2.118 | — | 0.263 | — |
| Parakeet (NumPy) | 2.357 | 4.984 | 1.917 | 0.469 |
| Parakeet (comprehension) | 9.482 | 3.202 | 1.942 | 0.217 |
| PyTorch (torch.compile) | 0.466 | — | 1.466 | — |
| JAX (jit) | 0.578 | — | 1.506 | — |
| Parakeet (par operators) | — | 1.895 | — | 0.208 |
| Parakeet (loop, 1T) | — | 53.884 | — | 0.262 |
| NumPy (broadcast) | — | 904.884 | — | 0.909 |
| Numba (parallel) | — | 3.238 | — | 0.461 |
| PyTorch (broadcast) | — | 49.463 | — | 0.055 |

### 2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)

![2D 5-Point Jacobi Stencil (1,024 × 1,024, 20 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 0.978 | 7.590 | 0.594 | 0.355 |
| Parakeet (par.parfor) | 24.551 | — | 0.342 | — |
| Parakeet (comprehension) | 0.788 | 8.066 | 0.369 | 0.285 |
| PyTorch (torch.compile) | 0.332 | — | 5.077 | — |
| JAX (jit) | 2.270 | — | 0.079 | — |
| Parakeet (par operators) | — | 4.378 | — | 0.248 |
| Parakeet (loop, 1T) | — | 57.625 | — | 0.293 |
| NumPy (slicing) | — | 46.647 | — | 0.041 |
| Numba (parallel) | — | 6.450 | — | 0.422 |
| PyTorch (conv2d) | — | 146.336 | — | 0.159 |

### Exponential Moving Average Scan (10,000,000 float32)

![Exponential Moving Average Scan (10,000,000 float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.scan) | 1.584 | — | 0.315 | — |
| JAX (associative_scan) | 0.880 | — | 1.604 | — |
| Parakeet (parallel scan) | — | 3.947 | — | 0.199 |
| Parakeet (SciPy lfilter) | — | 4.186 | — | 0.197 |
| Parakeet (1T) | — | 36.261 | — | 0.187 |
| SciPy (lfilter) | — | 57.892 | — | 0.057 |
| Numba (1T) | — | 31.667 | — | 0.150 |

### K-Means Lloyd Step (200,000 × 32, K = 64)

![K-Means Lloyd Step (200,000 × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy) | 4.087 | 9.603 | 0.876 | 0.445 |
| Parakeet (comprehension) | 4.116 | 9.424 | 0.735 | 0.467 |
| PyTorch (torch.compile) | 0.495 | — | 2.431 | — |
| JAX (jit) | 1.185 | — | 0.610 | — |
| Parakeet (loop, 1T) | — | 290.918 | — | 0.678 |
| NumPy (matmul + add.at) | — | 160.656 | — | 0.172 |
| Numba (parallel) | — | 11.844 | — | 2.336 |
| PyTorch (cdist + scatter) | — | 10.428 | — | 0.019 |
| scikit-learn (KMeans, 1 iter) | — | 54.963 | — | 0.101 |

<!-- end measurements -->

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

The native-input arms include conversion from the input named in the table. The prepacked arms start with the corresponding arrays. Both devices run the same long-read unitig scoring algorithm against a parallel Numba implementation and check all six outputs. RNA quantification includes a matched equivalence-class and EM comparison. Salmon's independent estimate includes CLI startup and file I/O. Backbone dihedrals preserve the sign of the Biotite reference. The Isovar joint pipeline starts with the same host read arrays and returns results to the host on both machines. A separate scalar reference checks every locus, including read classification, support counts and translated peptides. The OpenVax timing covers exhaustive contig branching from preconstructed reads.

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/v1.30.1/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (200 × 128 bp)

![Affine-gap Gotoh scores (200 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only, CUDA) | 8.613 | — | 0.549 | — |
| Parakeet (Biotite sequences to score) | 27.270 | 4.282 | 0.711 | 0.536 |
| Parakeet (score-only, multicore) | — | 1.185 | — | 0.352 |
| Parakeet (traceback, multicore) | — | 1.533 | — | 0.549 |
| Parakeet (traceback, 1T) | — | 22.169 | — | 0.543 |
| Biopython (C PairwiseAligner) | — | 13.134 | — | 0.016 |
| Biotite (Cython align_optimal) | — | 27.287 | — | 0.029 |
| parasail (C SIMD) | — | 11.213 | — | 0.011 |
| Numba (parallel) | — | 1.199 | — | 1.224 |

### Edit distance (1,000 × 256 bp)

![Edit distance (1,000 × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.767 | — | 0.630 | — |
| Parakeet (list[str] to result) | 45.993 | 2.231 | 0.623 | 0.257 |
| Parakeet (pandas Arrow strings to result) | 45.536 | 1.623 | 0.445 | 0.258 |
| Parakeet (Myers, multicore) | — | 0.594 | — | 0.543 |
| Parakeet (Myers, 1T) | — | 4.912 | — | 0.211 |
| Parakeet (naive DP, multicore) | — | 5.625 | — | 0.249 |
| edlib (C++ Myers) | — | 6.633 | — | 0.007 |
| rapidfuzz (C++ SIMD) | — | 5.330 | — | 0.005 |
| Numba (parallel) | — | 0.751 | — | 2.120 |

### 2048-bit Tanimoto 1-NN (256 × 8,192)

![2048-bit Tanimoto 1-NN (256 × 8,192)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 4.656 | — | 1.577 | — |
| PyTorch (torch.compile float32) | 0.761 | — | 3.435 | — |
| Parakeet (tiled, multicore) | — | 8.175 | — | 2.775 |
| Parakeet (tiled, 1T) | — | 60.157 | — | 0.442 |
| Parakeet (naive loop, 1T) | — | 94.100 | — | 0.282 |
| RDKit (C++ BulkTanimoto) | — | 326.380 | — | 0.324 |
| Numba (parallel) | — | 2.817 | — | 0.870 |
| SciPy (cdist jaccard) | — | 7,321.655 | — | 7.397 |

### Batched Kabsch 3D RMSD (2,000 × 128 CA)

![Batched Kabsch 3D RMSD (2,000 × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (par.map) | 1.262 | — | 4.268 | — |
| Parakeet (comprehension) | 1.272 | — | 4.241 | — |
| Parakeet (Biotite atoms to result) | 2.091 | — | 5.555 | — |
| PyTorch (batched SVD) | 1.910 | 8.921 | 0.901 | 0.036 |
| Parakeet (par.map, multicore) | — | 1.183 | — | 3.217 |
| Parakeet (comprehension, multicore) | — | 1.127 | — | 3.397 |
| Parakeet (naive loop, 1T) | — | 14.996 | — | 1.986 |
| NumPy (batched SVD) | — | 26.722 | — | 0.030 |
| Biotite (batched f32) | — | 23.618 | — | 0.025 |
| Parakeet (Biotite structures to result) | — | 2.694 | — | 2.948 |

### 6-channel BAM pileup (2M reads)

![6-channel BAM pileup (2M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (scatter_add) | 0.483 | — | 0.350 | — |
| PyTorch (scatter_add) | 0.871 | — | 0.025 | — |
| Parakeet (scatter, multicore) | — | 38.731 | — | 0.355 |
| Parakeet (scatter, 1T) | — | 44.369 | — | 0.258 |
| Parakeet (naive loop, 1T) | — | 36.306 | — | 0.256 |
| NumPy (6× bincount) | — | 76.778 | — | 0.085 |
| Numba (1T) | — | 32.627 | — | 0.286 |
| Numba (parallel) | — | 19.399 | — | 1.974 |
| PyTorch (scatter) | — | 32.987 | — | 0.035 |

### Backbone Ramachandran dihedrals (500 × 256)

![Backbone Ramachandran dihedrals (500 × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 0.278 | 0.925 | 0.663 | 0.364 |
| Parakeet (par.parfor) | 0.270 | 1.335 | 0.412 | 0.288 |
| Parakeet (NumPy) | 0.497 | 4.962 | 2.436 | 2.091 |
| Parakeet (Biotite atoms to result) | 1.873 | — | 7.048 | — |
| PyTorch (torch.compile) | 0.115 | — | 1.930 | — |
| JAX (jit) | 0.537 | — | 0.644 | — |
| Parakeet (loop, 1T) | — | 10.658 | — | 0.297 |
| NumPy (broadcast) | — | 44.253 | — | 0.049 |
| Biotite (dihedral) | — | 39.253 | — | 0.042 |
| Numba (parallel) | — | 1.112 | — | 1.223 |
| PyTorch (vectorized) | — | 10.733 | — | 0.020 |
| Parakeet (Biotite backbone to result) | — | 6.029 | — | 7.358 |

### C-alpha contact map (4,096 atoms, d < 8 Å)

![C-alpha contact map (4,096 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (comprehension) | 2.814 | — | 0.510 | — |
| Parakeet (filter_pairs) | 2.029 | — | 0.375 | — |
| Parakeet (Biotite atoms to result) | 3.948 | 3.965 | 0.490 | 0.320 |
| PyTorch (cdist + nonzero) | 0.908 | — | 0.049 | — |
| Parakeet (cell list, multicore) | — | 1.292 | — | 0.777 |
| Parakeet (filtered comprehension) | — | 1.600 | — | 0.280 |
| Parakeet (par.filter_pairs) | — | 3.241 | — | 0.264 |
| Parakeet (loop, 1T) | — | 18.752 | — | 0.267 |
| SciPy (cKDTree.query_pairs) | — | 6.141 | — | 0.007 |
| Biotite (CellList) | — | 9.970 | — | 0.016 |
| Numba (parallel O(N^2)) | — | 4.184 | — | 1.310 |
| SciPy (cdist full matrix) | — | 153.108 | — | 0.154 |

### FASTQ Q25 filter + canonical 21-mers (50k reads)

![FASTQ Q25 filter + canonical 21-mers (50k reads)](assets/release/bio-fastq_kmers_50k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling parfor) | 164.115 | 111.426 | 0.813 | 0.551 |
| Parakeet (FASTQ text pairs to result) | 216.082 | 156.581 | 0.819 | 0.632 |
| Parakeet (read comprehension) | — | 112.453 | — | 0.652 |
| Parakeet (rolling loop, 1T) | — | 644.724 | — | 1.011 |
| Numba (parallel rolling) | — | 578.016 | — | 3.565 |
| Biotite (KmerAlphabet) | — | 5,192.730 | — | 5.752 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 5.999 | — | 0.876 | — |
| Parakeet (list[str] to result) | 7.464 | 4.378 | 0.274 | 0.186 |
| Parakeet (packed, multicore) | — | 1.705 | — | 0.883 |
| Parakeet (packed, 1T) | — | 12.319 | — | 0.500 |
| Numba (same unitig scoring, parallel) | — | 1.450 | — | 0.002 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to abundance) | 10.258 | — | 0.919 | — |
| Parakeet (list[str] to abundance) | 52.790 | 56.889 | 0.975 | 0.835 |
| Parakeet (rolling EC + EM, multicore) | — | 9.054 | — | 0.772 |
| Parakeet (k-mer + EM, multicore) | — | 101.767 | — | 0.669 |
| Parakeet (rolling EC + EM, 1T) | — | 99.365 | — | 0.723 |
| salmon quant (C++ CLI, multithreaded) | — | 819.040 | — | 0.820 |
| Numba (parallel EC + EM) | — | 61.799 | — | 4.604 |

### Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)

![Isovar RNA-seq Variant Assembly & Translation (2,000 loci, 100,000 reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (joint pipeline) | 26.292 | 3.261 | 3.110 | 1.254 |
| Parakeet (par.parfor, 32T) | — | 3.667 | — | 1.683 |
| Parakeet (1T) | — | 32.975 | — | 0.033 |
| Numba (parallel, 32T) | — | 6.596 | — | 12.458 |
| isovar (openvax Python) | — | 15,218.106 | — | 15.340 |
| Python (pure reference) | — | 2,431.187 | — | 2.435 |

<!-- end measurements -->

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas inputs include conversion at the JIT boundary. The prepacked variants start with converted arrays. The A100 arms synchronize each call, check that it launched a CUDA kernel and compare the first result against the CPU implementation. Static queries, column arithmetic, indicator columns and outer alignment also have eager pandas references. The alignment workload starts with native Series carrying shuffled indexes and checks every output key and aligned value, including unmatched rows.

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/pandas_suite.py#L289)

<!-- measurements pandas -->

### Filter + GroupBy 4-Agg (500k rows, 64 groups)

![Filter + GroupBy 4-Agg (500k rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy + scatter) | 2.901 | 1.124 | 0.900 | 0.496 |
| Parakeet (pandas, dense keys) | 3.740 | 2.225 | 0.805 | 0.857 |
| Parakeet (SeriesGroupBy .agg) | 3.715 | 2.223 | 0.584 | 0.564 |
| Parakeet (pandas, dynamic keys) | 20.104 | 18.096 | 1.253 | 0.742 |
| Parakeet (direct pd.DataFrame) | 23.735 | 20.260 | 0.031 | 0.024 |
| pandas (eager) | — | 18.128 | — | 0.021 |

### Multi-Key GroupBy (500k rows, 512 groups)

![Multi-Key GroupBy (500k rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 61.556 | 22.681 | 1.245 | 0.603 |
| Parakeet (direct pd.DataFrame) | 69.454 | 33.206 | 0.069 | 0.055 |
| pandas (eager) | — | 19.024 | — | 0.019 |

### Left Join + Sort + Top-50 (200k rows, string col)

![Left Join + Sort + Top-50 (200k rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 15.373 | 9.188 | 1.066 | 1.040 |
| Parakeet (direct pd.DataFrame) | 20.782 | 12.418 | 0.022 | 0.013 |
| pandas (eager) | — | 8.772 | — | 0.011 |

### merge_asof Backward Join (200k x 200k)

![merge_asof Backward Join (200k x 200k)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.702 | 2.955 | 0.448 | 0.376 |
| Parakeet (direct pd.DataFrame) | 7.280 | 5.034 | 0.013 | 0.012 |
| pandas (eager) | — | 6.421 | — | 0.007 |

### Time-Series Rolling + EWM + Returns (500k rows)

![Time-Series Rolling + EWM + Returns (500k rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 11.130 | 5.447 | 0.470 | 0.527 |
| Parakeet (direct pd.Series) | 15.604 | 6.961 | 0.016 | 0.007 |
| pandas (eager) | — | 29.432 | — | 0.032 |

### EWM(span=19) Mean/Std + Expanding (500k rows)

![EWM(span=19) Mean/Std + Expanding (500k rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 20.684 | 8.480 | 0.819 | 0.540 |
| Parakeet (direct pd.Series) | 23.104 | 10.510 | 0.021 | 0.010 |
| pandas (eager) | — | 33.000 | — | 0.028 |

### String .str Pipeline (200k rows, 4 ops)

![String .str Pipeline (200k rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.885 | 1.137 | 0.475 | 0.381 |
| Parakeet (direct pd.Series Arrow) | 2.545 | 1.296 | 0.004 | 0.002 |
| pandas (eager, object str) | — | 17.434 | — | 0.022 |
| pandas (eager, pyarrow str) | — | 17.944 | — | 0.022 |

### Clean + Clip + Between + Rank (200k rows, 10% nulls)

![Clean + Clip + Between + Rank (200k rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 12.925 | 6.178 | 0.594 | 0.557 |
| Parakeet (direct pd.Series Float64) | 14.022 | 6.908 | 0.018 | 0.008 |
| pandas (eager) | — | 22.210 | — | 0.031 |

### cut Binning + GroupBy (500k rows, 10 bins)

![cut Binning + GroupBy (500k rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.226 | 3.090 | 0.506 | 0.336 |
| Parakeet (direct pd.DataFrame) | 7.070 | 5.954 | 0.008 | 0.007 |
| pandas (eager) | — | 20.570 | — | 0.024 |

### @par.record Portfolio Class (500k positions)

![@par.record Portfolio Class (500k positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (@par.record class) | 2.926 | 0.369 | 0.300 | 0.188 |
| Python class + NumPy (eager) | — | 2.728 | — | 0.004 |

### Idiomatic GC-Content (10M DNA bases)

![Idiomatic GC-Content (10M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 3.136 | 1.950 | 0.273 | 0.152 |
| Parakeet (Alphabet LUT) | 3.223 | 0.751 | 0.265 | 0.150 |
| Parakeet (loop) | 2.685 | — | 0.271 | — |
| Parakeet (loop, 1T) | — | 0.369 | — | 0.175 |
| NumPy (broadcast) | — | 17.844 | — | 0.016 |

### Outer alignment of shuffled Series (4,096 rows per side)

![Outer alignment of shuffled Series (4,096 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas inputs) | 3.309 | 1.798 | 1.830 | 0.955 |
| pandas (eager) | — | 0.331 | — | 0.001 |

### Static query and column arithmetic (500k rows)

![Static query and column arithmetic (500k rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native pandas input) | 6.909 | 3.642 | 0.395 | 0.255 |
| pandas (eager) | — | 6.121 | — | 0.010 |

### Dictionary-encoded indicator columns (500k rows)

![Dictionary-encoded indicator columns (500k rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native categorical input) | 1.992 | 1.394 | 0.462 | 0.356 |
| pandas (eager) | — | 3.031 | — | 0.005 |

<!-- end measurements -->

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

First-call measurements include setup and execution. The shape sweep below runs successive sizes in the same process. Its first-call column includes compilation only when that call needs a new specialization.

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 0.378 | 0.515 |
| Parakeet (comprehension) | 0.423 | 0.325 |
| Parakeet (par.* combinators) | 0.489 | 0.331 |
| Parakeet (par.map) | 0.469 | 0.320 |
| Parakeet (for loop) | 0.426 | 0.321 |
| Numba (parallel) | 0.306 | 0.903 |
| Faiss (IndexFlatL2) | 0.048 | 0.004 |
| SciPy (cKDTree) | 4.975 | 0.006 |
| scikit-learn (brute) | 1.318 | 0.017 |
| PyKeOps | 0.066 | 4.330 |
| PyTorch (cdist) | 0.197 | 0.008 |
| NumPy | 9.331 | 0.010 |
| JAX jit (blocked GEMM) | 1.276 | 0.144 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.172 | 0.384 |
| Parakeet (par.nn helpers) | 1.218 | 0.271 |
| Parakeet (comprehension) | 0.501 | 0.233 |
| Parakeet (par.* combinators) | 1.208 | 0.271 |
| Parakeet (for loop) | 3.891 | 0.266 |
| Numba (parallel) | 0.583 | 1.254 |
| PyKeOps | 0.235 | 4.072 |
| SciPy (cdist) | 1.030 | 0.009 |
| PyTorch (cdist) | 0.228 | 0.004 |
| NumPy | 11.534 | 0.011 |
| JAX jit (blocked GEMM) | 1.517 | 0.094 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 2.451 | 0.004 |
| Parakeet (comprehension) | 1.790 | 0.002 |
| Parakeet (par.* combinators) | 1.579 | 0.001 |
| Parakeet (par.map) | 1.407 | 0.002 |
| Parakeet (for loop) | 1.374 | 0.002 |
| Numba (parallel) | 3.778 | 0.004 |
| Faiss (IndexFlatL2) | 0.584 | 0.002 |
| SciPy (cKDTree) | 11.536 | 0.016 |
| scikit-learn (brute) | 17.002 | 0.017 |
| PyKeOps | 2.234 | 0.004 |
| PyTorch (cdist) | 0.968 | 0.007 |
| NumPy | 553.817 | 0.560 |
| JAX jit (blocked GEMM) | 4.467 | 0.071 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 3.766 | 0.004 |
| Parakeet (par.nn helpers) | 3.656 | 0.004 |
| Parakeet (comprehension) | 2.976 | 0.003 |
| Parakeet (par.* combinators) | 3.725 | 0.004 |
| Parakeet (for loop) | 17.991 | 0.020 |
| Numba (parallel) | 5.836 | 0.007 |
| PyKeOps | 4.388 | 0.006 |
| SciPy (cdist) | 89.664 | 0.083 |
| PyTorch (cdist) | 7.928 | 0.082 |
| NumPy | 593.452 | 0.585 |
| JAX jit (blocked GEMM) | 10.322 | 0.115 |

### Causal self-attention

1 × 4 × 512 × 64 · 1 × 4 × 512 × 64 · 1 × 4 × 512 × 64

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.325 | 0.257 |
| Parakeet (par.nn helpers) | 1.380 | 0.258 |
| Parakeet (par.* combinators) | 7.161 | 0.801 |
| PyTorch SDPA | 0.374 | 0.003 |
| NumPy | 4.561 | 0.009 |
| JAX jit (causal SDPA) | 2.208 | 0.112 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (NumPy broadcast) | 1.409 | 0.245 |
| Parakeet (par.nn helpers) | 1.470 | 0.248 |
| Parakeet (par.* combinators) | 3.711 | 0.209 |
| PyTorch (cross_entropy) | 0.141 | 0.001 |
| NumPy | 2.169 | 0.013 |
| JAX jit (blocked logsumexp) | 2.136 | 0.110 |

### GBDT histogram split

262,144 · 262,144 · 262,144

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (par.* combinators) | 0.445 | 0.240 |
| Parakeet (comprehension) | 0.378 | 0.236 |
| Parakeet (NumPy broadcast) | 0.405 | 0.235 |
| Parakeet (for loop) | 0.394 | 0.230 |
| Numba (parallel) | 0.590 | 1.711 |
| Numba (serial) | 0.259 | 0.314 |
| PyTorch (scatter_add) | 0.541 | 0.001 |
| NumPy | 0.695 | 0.001 |
| JAX jit (segment sum) | 0.604 | 0.062 |

<!-- end measurements -->

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}


Each worker checked out the measured v1.30.1 candidate commit listed below. Each CPU worker had its affinity restricted to 32 logical CPUs. GPU timings use hardware CUDA with synchronized measurements. The raw bundles include per-stage hardware and software provenance, input shapes and the observations for each implementation. Every suite bundle was checked for failed jobs and numerical mismatches. A memory limit or unsupported operation appears in its table row. An em dash means the harness did not report that measurement.

<!-- hardware records -->

Measured commit [`204d2928780c`](https://github.com/iskandr/parakeet/commit/204d2928780cab7e8e2c187529f9278853a8ee2e).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100 80GB PCIe, NVIDIA A100-SXM4-80GB | 3.12.3 | 2.5.5 | 2.15.0+cu132 | 0.12.1 |
| 32-core CPU | 32 logical CPUs per worker | 3.12.16 | 2.5.5 | 2.15.0+cpu | 0.12.1 |

A100 runs · [array, pairwise, guide](https://modal.com/apps/iskandr/main/ap-vTwuL8zeWepkGzKmRbRB1u) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-Z4zwKmW9HzXMENW2llqGtm) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-Cl8w17dlQqyaFe4MnEzPMm) · [cuda_compilers](https://modal.com/apps/iskandr/main/ap-8gSnkfWaurwhgfBhUXaO33) · [local_containers](https://modal.com/apps/iskandr/main/ap-nDB8VzuWrU2dJtDOdJSIFV) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-sWg63kkabgjnyFtJTqgLvB) · [index_networks](https://modal.com/apps/iskandr/main/ap-OAkpa5x78YthQgUc8QOXOH) · [isovar](https://modal.com/apps/iskandr/main/ap-wGX4Z9joLixMP2nRJoVys6) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-SeWZEOMyy0J5KgU4z8rC82) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-Ffv6PuiQ9nLi9MIiNmgDSE) · [diverse, scientific, bio](https://modal.com/apps/iskandr/main/ap-k4PVjx4Buk5T27CxMp5pnl) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-FXigqUTq52L5FUkbVUz6wJ) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-D8mmSjnjeuPkdQg7E7RShs) · [pandas](https://modal.com/apps/iskandr/main/ap-SnpT6VqToYjdjNDF3qmti7) · [torch_interop](https://modal.com/apps/iskandr/main/ap-b80syWjjIiCMQrStzCoxf4) · [nanogpt](https://modal.com/apps/iskandr/main/ap-DONXtbt29WVlsJSDEO6VZZ) · [trees](https://modal.com/apps/iskandr/main/ap-m7VkMtebhoSuUFcMJDZ7Vj) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-vQdcCkeFDeL8KIE5vJ9Wr2)

32-core CPU runs · [array, shape_reuse](https://modal.com/apps/iskandr/main/ap-ucResuavgI8NRkp8FzhdIv) · [atomistic_inputs](https://modal.com/apps/iskandr/main/ap-qe8cM7tWeZH4ewEJwtt1Wf) · [bio, isovar](https://modal.com/apps/iskandr/main/ap-dJft04BH685ZeZvKfe2qSi) · [columnar_inputs](https://modal.com/apps/iskandr/main/ap-mxGzJeCplg9cZT3KVvXqOs) · [local_containers](https://modal.com/apps/iskandr/main/ap-oW5P1jHhsRH7P1effX7NLF) · [dictionary_columns](https://modal.com/apps/iskandr/main/ap-BoayYGy9Bj1r10f8wTVoPw) · [index_networks](https://modal.com/apps/iskandr/main/ap-wE3lryCul7awaUVwEDEPqW) · [ragged_inputs](https://modal.com/apps/iskandr/main/ap-rGy33ApH7nThyUhmFmjZ94) · [labeled_arrays](https://modal.com/apps/iskandr/main/ap-88hERkAxgpE49ucROI0buG) · [diverse, guide](https://modal.com/apps/iskandr/main/ap-B1GjXqGk9YEDHJF2AAXjVl) · [packed_sequences](https://modal.com/apps/iskandr/main/ap-LXMBqzJZNL7Fhyr3A6qBhO) · [scientific, trees, pandas](https://modal.com/apps/iskandr/main/ap-jgxbdCqwZeDo1F2dRLeOTl) · [segmented_normalization](https://modal.com/apps/iskandr/main/ap-QQkiR7Zwn9Bbav6ogrEuGI) · [torch_interop](https://modal.com/apps/iskandr/main/ap-5ar4miZoBbh9zNAs4Uk5oZ) · [nanogpt](https://modal.com/apps/iskandr/main/ap-dpkcBF36SsCpql74eDoMsY) · [wavefront_stencils](https://modal.com/apps/iskandr/main/ap-AT2hM540DIhhJYVf8Yu1T2)

<!-- end hardware records -->

- [NVIDIA A100 results](assets/suite-a100.json)
- [32-core CPU results](assets/suite-cpu32.json)
- [Earlier hardware baselines](benchmarks-archive.md)
- [Implementation and benchmark registry](https://github.com/iskandr/parakeet/tree/v1.30.1/benchmarks)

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
| Parakeet (planned) | 0.192 | 0.497 | 0.671 | 0.372 |
| Parakeet (source order) | 213.609 | 5.431 | 1.028 | 0.156 |
| JAX jit (factored) | 0.194 | 0.549 | 0.182 | 0.102 |

### Boolean reachability (512 × 256 × 384)

![Boolean reachability (512 × 256 × 384)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.183 | 0.751 | 0.454 | 0.164 |
| Parakeet (source order) | 0.719 | 0.270 | 0.357 | 0.143 |
| JAX jit (factored) | 0.219 | 0.161 | 0.178 | 0.040 |

### Minimum bottleneck cost (512 × 256 × 384)

![Minimum bottleneck cost (512 × 256 × 384)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.134 | 0.268 | 0.451 | 0.178 |
| Parakeet (source order) | 0.975 | 0.545 | 0.418 | 0.162 |
| JAX jit (factored) | 0.216 | 0.396 | 0.103 | 0.052 |

### Shared input projections (4,096 rows, widths 256 / 193 / 128)

![Shared input projections (4,096 rows, widths 256 / 193 / 128)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 0.295 | 0.578 | 0.580 | 0.158 |
| Parakeet (separate projections) | 0.343 | 0.543 | 0.550 | 0.006 |
| JAX jit (factored) | 0.310 | 1.547 | 2.933 | 0.048 |

<!-- end measurements -->

## 18. Nested CSR log pooling and gradient

Both implementations take the same two offset arrays and packed scores. The timed call returns the pooled objective and the gradient of every input score. A float64 NumPy calculation supplies independent reference values.

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (4,096 groups × 8 features)

![Nested CSR log pooling and gradient (4,096 groups × 8 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.304 | 2.817 | 0.584 | 0.668 |
| JAX jit (sorted segment reductions) | 0.458 | 5.316 | 0.293 | 0.472 |

<!-- end measurements -->


## 19. N-dimensional causal wavefronts

The same scalar recurrence runs on a three-dimensional grid with three predecessor offsets. A serial float64 reference checks the final corner and its directional derivative. Parakeet differentiates the scalar recurrence in IndexWavefront and advances the value and tangent together. JAX applies jvp to a whole-hyperplane implementation that retains the previous two planes. Both arms check the result pair on each device.

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (48 × 64 × 80)

![3D causal stencil value and directional derivative (48 × 64 × 80)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 1.103 | 2.615 | 0.486 | 0.201 |
| JAX jit (rolling hyperplane JVP) | 3.285 | 6.097 | 0.209 | 0.234 |

### 3D causal stencil (48 × 64 × 80)

![3D causal stencil (48 × 64 × 80)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.827 | 1.502 | 0.642 | 0.462 |
| JAX jit (rolling hyperplanes) | 3.570 | 1.869 | 0.312 | 0.261 |

<!-- end measurements -->

## 20. Dictionary label comparisons

Native-input timings include the pandas or Arrow adapter and any host-to-device transfer on each call. The resident-input comparison gives both compilers integer codes, a validity mask and a fixed label domain. Every arm checks all one million output values.

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (1M rows)

![Dictionary equality from native host columns (1M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 0.901 | 1.609 | 0.333 | 0.483 |
| Parakeet (Arrow input) | 4.893 | 4.636 | 0.233 | 0.197 |
| pandas Categorical | — | 0.045 | — | 0.000 |

### Dictionary equality from resident integer codes (1M rows)

![Dictionary equality from resident integer codes (1M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.187 | 0.955 | 0.193 | 0.160 |
| JAX jit (static dictionary) | 0.209 | 0.297 | 0.080 | 0.094 |

<!-- end measurements -->

## 21. Sub-byte sequence indexing

Both implementations gather from the same packed byte buffer with a three-item offset. An independent reference unpacks the bytes and checks every output code.

<!-- measurements packed_sequences -->

### 2-bit gather (1,048,576 indices from 4M symbols)

![2-bit gather (1,048,576 indices from 4M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.291 | 0.609 | 0.329 | 0.421 |
| JAX jit (packed gather) | 0.243 | 0.515 | 0.108 | 0.112 |

<!-- end measurements -->

## 22. One PyTorch function across compilers

The same PyTorch projection, activation and reduction run under three execution modes. A float64 reference checks every output. The CUDA path verifies shared tensor storage, execution on a non-default PyTorch stream, and device residency across each call.

The module comparison runs the same two-block native PyTorch nanoGPT through each compiler. Each step computes the loss and every parameter gradient and checks them against eager PyTorch. The A100 run records input pointer identity, device uploads, downloads and kernel launches. This workload excludes the optimizer update. Section 6 times the full training step.

<!-- measurements torch_interop -->

### Indexed tanh forward and gradients (8,192 rows × 32 features)

![Indexed tanh forward and gradients (8,192 rows × 32 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.673 | 15.970 | 0.005 | 0.635 |
| PyTorch eager | 0.397 | 5.165 | 0.001 | 0.005 |
| torch.compile | 0.394 | 0.504 | 1.435 | 2.441 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 13.925 | 341.745 | 17.569 | 20.858 |
| PyTorch eager | 5.380 | 46.067 | 0.008 | 0.123 |
| torch.compile | 2.788 | 17.387 | 8.874 | 7.462 |

### PyTorch linear, tanh and mean (1,024 × 128 × 256)

![PyTorch linear, tanh and mean (1,024 × 128 × 256)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 9.794 | 1.628 | 1.984 | 0.549 |
| PyTorch eager | 0.069 | 0.313 | 0.189 | 0.032 |
| torch.compile | 0.139 | 0.419 | 4.739 | 18.805 |

<!-- end measurements -->

## 23. Labeled climate arrays

The native xarray and compiled arms multiply fields with reversed spatial dimension order, compute adjacent time differences and average over latitude. Both check the output labels, dtype and numerical values against a float64 reference.

<!-- measurements labeled_arrays -->

### Weighted temperature differences (48 × 192 × 256)

![Weighted temperature differences (48 × 192 × 256)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.466 | 2.823 | 1.813 | 0.973 |
| xarray with CuPy | 0.404 | — | 0.291 | — |
| xarray with NumPy | — | 4.319 | — | 0.011 |

### Datetime range and 4 × 3 spatial means (96 × 128 × 96)

![Datetime range and 4 × 3 spatial means (96 × 128 × 96)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 0.914 | 3.054 | 0.536 | 1.392 |
| xarray with CuPy | 0.667 | — | 0.106 | — |
| xarray with NumPy | — | 11.348 | — | 0.018 |

<!-- end measurements -->

## 24. Sparse products and alignment coverage

The sparse workload normalizes the rows of a CSR matrix and applies it to 16 dense feature columns. The coverage workload counts aligned bases in a half-open interval with mapping-quality, flag and reference filters. The Arrow arm includes validation and transfer to the selected device. The resident arms start with buffers on that device. An independent interval oracle checks counts at every position.

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (8,192 rows × 16 features)

![Row-normalized sparse product (8,192 rows × 16 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 0.451 | 2.571 | 0.511 | 0.358 |
| CuPy sparse | 0.633 | — | 10.819 | — |
| SciPy sparse | — | 6.850 | — | 0.011 |

### Aligned-base coverage (8,192 records × 32,768 positions)

![Aligned-base coverage (8,192 records × 32,768 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 0.723 | 2.390 | 0.541 | 0.433 |
| CuPy | 1.926 | — | 6.807 | — |
| Parakeet (Arrow batch to result) | 2.560 | 3.460 | 0.004 | 0.003 |
| NumPy | — | 0.661 | — | 0.001 |

<!-- end measurements -->

## 25. Typed posting indexes

Each arm builds a deduplicated index over 32,768 key-value pairs, answers 16,384 queries, and returns the sums to the host. The CUDA measurements include transfers. A separate Python dictionary of sets verifies every answer. [Workload and vectorized comparison](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (32,768 entries × 16,384 queries)

![Posting index from host arrays (32,768 entries × 16,384 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 8.179 | 17.539 | 2.511 | 0.867 |
| CuPy | 0.894 | — | 5.997 | — |
| NumPy | — | 3.978 | — | 0.005 |

<!-- end measurements -->

## 26. Periodic atomistic and molecular workloads

Both devices construct the directed periodic neighbor list of a perturbed argon lattice. The comparison uses the minimum image for this cubic benchmark cell and cutoff. Focal correctness tests also compare every image against ASE in a skewed cell. Force measurements include the energy and its coordinate gradient on a fixed neighbor list. Fingerprint measurements include separate resident and SMILES-to-similarity timings. [Implementation and reference arms](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (216 atoms)

![Periodic neighbors (216 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.974 | 0.901 | 1.474 | 0.956 |
| CuPy | 0.849 | — | 6.631 | — |
| NumPy | — | 8.302 | — | 0.008 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.418 | 1.134 | 0.921 | 0.623 |
| CuPy | 0.496 | — | 1.073 | — |
| NumPy | — | 0.735 | — | 0.001 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.298 | 0.997 | 1.425 | 0.463 |
| CuPy | 0.299 | — | 0.277 | — |
| NumPy | — | 0.522 | — | 0.001 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.468 | 1.957 | 0.839 | 0.744 |
| CuPy | 0.850 | — | 0.094 | — |
| NumPy | — | 1.329 | — | 0.002 |

### Graph message passing (16 features)

![Graph message passing (16 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.289 | 0.741 | 0.317 | 0.275 |
| CuPy | 0.124 | — | 0.383 | — |
| NumPy | — | 0.351 | — | 0.001 |

### Resident fingerprint query (256 molecules)

![Resident fingerprint query (256 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.310 | 0.179 | 0.226 | 0.219 |
| RDKit bulk (CPU) | 0.025 | 0.041 | 0.000 | 0.000 |

### SMILES to fingerprint similarities

![SMILES to fingerprint similarities](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.958 | 9.964 | 0.010 | 0.010 |
| RDKit parse and bulk (CPU) | 5.310 | 6.078 | 0.005 | 0.006 |

<!-- end measurements -->

## 27. Irregular histories, token counts and grouped products

Each implementation sums events with a matching code in the last 50 ticks of each history and counts non-padding tokens in each row of a separate packed batch. The timed inputs are resident and include empty rows. A row-by-row host calculation checks each reduction. The grouped product uses 32 variable-height matrices, including empty groups and one 512-row group. Every output is checked against a per-group float64 reference. Native JAX ragged_dot and Parakeet receive resident packed rows and per-group weights. [Workloads and references](https://github.com/iskandr/parakeet/blob/v1.30.1/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (32 groups, 128 × 64 weights)

![Packed grouped products (32 groups, 128 × 64 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.278 | 0.916 | 0.413 | 0.560 |
| JAX ragged_dot | 0.238 | 5.350 | 2.709 | 0.199 |

### Windowed event sums (8,192 histories)

![Windowed event sums (8,192 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.225 | 0.681 | 0.221 | 0.240 |
| CuPy | 0.328 | — | 4.562 | — |
| NumPy | — | 1.657 | — | 0.006 |

### Non-padding token counts (8,192 rows)

![Non-padding token counts (8,192 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.241 | 0.564 | 0.204 | 0.196 |
| CuPy | 0.198 | — | 0.162 | — |
| NumPy | — | 1.006 | — | 0.002 |

<!-- end measurements -->
