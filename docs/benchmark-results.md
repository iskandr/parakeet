# Full benchmark results

Parakeet v2.6.0 was measured on an NVIDIA A100 and a 32-core CPU.
[Highlights](release-benchmarks.md) · [First calls](#cold-compile-times-first-call-vs-warmed-runtime) · [Hardware and methodology](#hardware-methodology-and-raw-data) · [A100 data](assets/suite-a100.json) · [CPU data](assets/suite-cpu32.json)

Bars show warm medians in milliseconds. Dots show individual calls.
First-call times include setup, compilation and execution in seconds.
A dash marks a missing measurement.

The compilation tables count overlapping work once. Kernel hits reuse
loaded CUDA functions. Binary hits reuse files on disk.
[Timing definitions](performance.md#first-call-and-reuse)

## Exact nearest neighbor {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

Find the closest reference to each query by squared Euclidean distance.
The full array of pairwise differences would take 77 GB. Faiss uses a flat
L2 index. Blocked JAX processes 128 queries at a time.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/algebraic_gallery.py#L44) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.949 | 111.006 | 1.658 | 1.374 |
| Parakeet (comprehension) | 9.914 | 113.014 | 0.163 | 0.410 |
| Parakeet (parallel primitives) | 9.977 | 109.672 | 0.594 | 0.379 |
| Parakeet (mapped kernel) | 9.934 | 112.019 | 0.152 | 0.379 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.997 | 322.305 | 0.190 | 0.383 |
| torch.compile | 5.274 | 199.587 | 8.960 | 15.216 |
| PyTorch (blocked GEMM) | 14.504 | 4,347.074 | 0.015 | 4.121 |
| torch.compile (broadcast) | 18.561 | — | 4.502 | — |
| JAX jit | 32.748 | — | 4.718 | — |
| JAX jit (blocked GEMM) | 8.220 | 149.050 | 2.188 | 0.320 |
| Faiss (IndexFlatL2) | 4.911 | 89.159 | 0.079 | 0.120 |
| PyKeOps | 14.431 | 327.943 | 0.139 | 7.375 |
| Numba (parallel) | — | 479.527 | — | 1.951 |
| SciPy (cKDTree) | — | 883.243 | — | 0.837 |
| scikit-learn (brute) | — | 1,614.018 | — | 1.583 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 295.713 | — | 1.868 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,139.318 | 481.509 | 1,620.827 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 143.886 | 1.811 | 145.697 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.836 | 447.982 | 577.818 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 133.175 | 1.755 | 134.930 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,091.486 | 0.000 | 1,091.486 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 275.227 | 0.000 | 275.227 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 266.387 | 0.000 | 266.387 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 262.336 | 0.000 | 262.336 | 0 | 0 |

<!-- end measurements -->

## Gaussian kernel regression {#gaussian-rbf-kernel-regression}

Average the training targets using distance-based weights. The CUDA
comprehension computes and normalizes the weights in one kernel.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/algebraic_gallery.py#L201) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.364 | 48.127 | 0.911 | 1.343 |
| Parakeet (nn helpers) | 12.353 | 47.872 | 0.154 | 0.146 |
| Parakeet (comprehension) | 11.436 | 126.626 | 0.854 | 0.470 |
| Parakeet (parallel primitives) | 11.416 | 48.214 | 0.148 | 0.138 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.453 | 401.801 | 0.032 | 0.476 |
| torch.compile | 3.819 | 164.276 | 4.704 | 1.242 |
| PyTorch (blocked GEMM) | 13.070 | 2,699.314 | 0.024 | 2.587 |
| torch.compile (broadcast) | 9.857 | — | 5.320 | — |
| JAX jit | 19.491 | — | 1.763 | — |
| JAX jit (blocked GEMM) | 6.174 | 188.866 | 2.562 | 0.267 |
| PyKeOps | 11.095 | 282.960 | 0.117 | 5.650 |
| Numba (parallel) | — | 321.046 | — | 1.483 |
| SciPy (cdist) | — | 4,729.272 | — | 4.970 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 264.471 | — | 1.464 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 128.818 | 763.935 | 892.752 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 134.230 | 1.411 | 135.641 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 129.969 | 707.021 | 836.989 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.125 | 1.405 | 130.530 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,272.414 | 0.000 | 1,272.414 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 94.591 | 0.000 | 94.591 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 341.171 | 0.000 | 341.171 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 87.038 | 0.000 | 87.038 | 0 | 0 |

<!-- end measurements -->

## Causal self-attention {#causal-self-attention}

Each token attends only to itself and earlier tokens. Both Parakeet
implementations use online softmax on CUDA.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/algebraic_gallery.py#L483) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

3 inputs · 8 × 16 × 2,048 × 64 each

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 5.383 | 67.281 | 0.274 | 0.375 |
| Parakeet (nn helpers) | 5.386 | 67.853 | 0.175 | 0.175 |
| Parakeet (parallel primitives) | 4.123 | 67.902 | 2.352 | 0.420 |
| CuPy | 33.628 | — | 1.108 | — |
| PyTorch SDPA | 3.371 | 6,788.914 | 0.016 | 7.783 |
| torch.compile | 3.454 | 6,990.381 | 0.136 | 6.882 |
| JAX jit | 6.597 | — | 2.573 | — |
| JAX jit (causal SDPA) | 6.599 | 535.108 | 0.669 | 0.469 |
| Numba (parallel) | — | 549.038 | — | 1.782 |
| NumPy | — | 3,708.468 | — | 4.215 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 156.150 | 104.871 | 261.021 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 158.043 | 3.910 | 161.953 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 239.142 | 2,100.785 | 2,339.927 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 299.295 | 0.000 | 299.295 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 102.997 | 0.000 | 102.997 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 348.188 | 0.000 | 348.188 | 0 | 0 |

<!-- end measurements -->

## Tree splits and training {#gbdt-histogram-split-and-decision-tree-training}

The split test bins gradients and Hessians and selects the best threshold.
The tree tests compare balanced and skewed data. Parakeet starts with host
arrays and returns the tree to the host. XGBoost starts with a prepared matrix.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/algebraic_gallery.py#L293) · [`cudatree_gbdt.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/cudatree_gbdt.py#L311) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/release_comparison.py#L611) · [`tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

3 inputs · 16M each

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.731 | 1.636 | 0.519 | 0.179 |
| Parakeet (comprehension) | 0.716 | 1.644 | 0.391 | 0.171 |
| Parakeet (array expressions) | 0.822 | 1.663 | 0.182 | 0.176 |
| Parakeet (for loop) | 0.819 | 1.732 | 0.287 | 0.174 |
| CuPy | 6.735 | — | 1.114 | — |
| PyTorch (scatter_add) | 10.642 | 37.097 | 0.067 | 0.037 |
| torch.compile | 5.378 | 37.256 | 0.824 | 0.913 |
| JAX jit | 6.834 | — | 0.495 | — |
| JAX jit (segment sum) | 8.648 | 39.137 | 0.420 | 0.090 |
| Numba (parallel) | — | 1.963 | — | 1.299 |
| Numba (serial) | — | 19.972 | — | 0.314 |
| NumPy | — | 57.018 | — | 0.058 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 180.737 | 329.891 | 510.627 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 167.727 | 215.359 | 383.086 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 172.291 | 1.612 | 173.903 | 4 | 0 |
    | Parakeet (for loop) | A100 | 169.060 | 109.573 | 278.633 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 173.921 | 0.000 | 173.921 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 166.437 | 0.000 | 166.437 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 170.565 | 0.000 | 170.565 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 169.114 | 0.000 | 169.114 | 0 | 0 |

### Single-tree training on balanced data

250k rows × 32 features, depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 633.959 | 38.948 | 3.667 | 1.618 |
| Parakeet (BFS->DFS) | 635.504 | 38.765 | 2.804 | 0.960 |
| XGBoost (CUDA hist, 1 tree) | 7.939 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,216.422 | — | 0.355 | — |
| CatBoost (CPU, 1 tree) | — | 141.948 | — | 0.203 |
| scikit-learn (HistGB) | — | 383.001 | — | 0.435 |
| LightGBM (1 tree) | — | 9.992 | — | 0.874 |
| XGBoost (hist, 1 tree) | — | 3.635 | — | 0.394 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,134.349 | 211.035 | 2,345.384 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,398.099 | 356.862 | 1,754.961 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,437.695 | 0.000 | 1,437.695 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 911.248 | 0.000 | 911.248 | 0 | 0 |

### Single-tree training on skewed data

250k rows × 32 features, depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 356.335 | 17.911 | 0.418 | 0.024 |
| Parakeet (BFS->DFS) | 354.976 | 16.217 | 0.374 | 0.017 |
| XGBoost (CUDA hist, 1 tree) | 8.296 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,209.695 | — | 0.294 | — |
| CatBoost (CPU, 1 tree) | — | 136.508 | — | 0.151 |
| scikit-learn (HistGB) | — | 379.279 | — | 0.395 |
| LightGBM (1 tree) | — | 26.085 | — | 0.130 |
| XGBoost (hist, 1 tree) | — | 3.386 | — | 0.042 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Linear cross-entropy {#linear-cross-entropy}

Project each input, normalize the scores and look up the target class.
A dense float32 score matrix would take 1.07 GB.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/algebraic_gallery.py#L617) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.019 | 131.176 | 2.613 | 0.339 |
| Parakeet (nn helpers) | 15.779 | 130.777 | 0.134 | 0.211 |
| Parakeet (parallel primitives) | 15.788 | 131.067 | 0.616 | 0.368 |
| CuPy | 19.280 | — | 0.922 | — |
| PyTorch (cross_entropy) | 6.039 | 207.506 | 0.008 | 0.425 |
| torch.compile | 3.886 | 145.206 | 2.100 | 1.241 |
| JAX jit | 4.406 | — | 2.237 | — |
| JAX jit (blocked logsumexp) | 7.673 | 117.342 | 2.214 | 0.187 |
| Numba (parallel) | — | 842.013 | — | 1.221 |
| NumPy | — | 912.492 | — | 0.900 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,129.127 | 461.413 | 2,590.540 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 111.073 | 1.408 | 112.481 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 145.516 | 448.590 | 594.106 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 202.546 | 0.000 | 202.546 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 76.640 | 0.000 | 76.640 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 232.290 | 0.000 | 232.290 | 0 | 0 |

<!-- end measurements -->

## nanoGPT training {#end-to-end-nanogpt-training-nvidia-a100}

One step includes the forward pass, backpropagation and an Adam update.
The first gradients and updates are checked against eager PyTorch FP32.
Launch counts include generated and vendor kernels.

[`nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/nanogpt.py#L47) · [Parakeet training](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/nanogpt_bench.py#L352) · [PyTorch and JAX](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT · 2 layers (batch 16, 64 tokens, width 128)

![nanoGPT · 2 layers (batch 16, 64 tokens, width 128)](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.396 | 14.133 | 0.525 | 0.128 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.512 | 8.432 | 9.015 | 3.500 | 4.7e-08 | 9.2e-08 | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 2.958 | 13.747 | 6.272 | 2.130 | 4.5e-08 | 7.6e-08 | 166 |
| Parakeet NumPy functional TF32 | 2.821 | Not run on this backend | 5.661 | — | 7.6e-05 | — | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 2.999 | Not run on this backend | 5.755 | — | 7.7e-05 | — | 166 |
| torch.compile FP32 | 4.315 | 10.634 | 17.338 | 19.624 | 9.2e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.386 | — | 6.244 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 4.423 | — | 10.641 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.408 | 20.221 | 59.286 | 0.540 | 9.7e-08 | 1e-07 | — |
| JAX jit TF32 | 1.889 | — | 18.418 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,568.865 | 3,057.987 | 8,626.853 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 3,344.656 | 2,731.194 | 6,075.850 | 17 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,848.644 | 2,587.062 | 5,435.706 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 2,970.253 | 2,587.597 | 5,557.850 | 21 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,440.602 | 0.000 | 3,440.602 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,078.279 | 0.000 | 2,078.279 | 0 | 0 |

### nanoGPT · 4 layers (batch 32, 128 tokens, width 256)

![nanoGPT · 4 layers (batch 32, 128 tokens, width 256)](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.912 | 71.283 | 0.038 | 0.100 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.242 | 71.928 | 5.081 | 2.933 | 1.5e-07 | 1.7e-07 | 285 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 12.990 | 103.940 | 4.733 | 2.773 | 1.5e-07 | 2e-07 | 294 |
| Parakeet NumPy functional TF32 | 6.042 | Not run on this backend | 4.806 | — | 7.8e-05 | — | 293 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 6.181 | Not run on this backend | 4.440 | — | 7.8e-05 | — | 302 |
| torch.compile FP32 | 8.515 | 48.484 | 13.097 | 8.179 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.116 | — | 10.247 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.412 | — | 10.655 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.914 | 139.115 | 88.111 | 0.858 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.678 | — | 27.023 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,450.101 | 256.309 | 4,706.410 | 36 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 4,334.244 | 64.822 | 4,399.066 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,653.529 | 803.661 | 4,457.189 | 37 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,528.895 | 583.223 | 4,112.118 | 43 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,784.646 | 0.000 | 2,784.646 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,642.228 | 0.000 | 2,642.228 | 0 | 0 |

### nanoGPT · 6 layers (batch 32, 256 tokens, width 384)

![nanoGPT · 6 layers (batch 32, 256 tokens, width 384)](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.302 | 431.781 | 0.070 | 0.567 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 46.887 | 392.606 | 6.242 | 3.831 | 1.8e-07 | 1.5e-07 | 395 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 47.315 | 333.504 | 5.963 | 3.584 | 1.8e-07 | 1.4e-07 | 408 |
| Parakeet NumPy functional TF32 | 18.991 | Not run on this backend | 5.960 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 20.401 | Not run on this backend | 4.920 | — | 8.2e-05 (6 outlier leaves) | — | 426 |
| torch.compile FP32 | 45.474 | 244.877 | 17.815 | 10.365 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.929 | — | 16.001 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 14.455 | — | 12.619 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.949 | 537.393 | 79.921 | 1.446 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 20.105 | — | 28.572 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,499.819 | 65.152 | 5,564.971 | 39 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 5,374.024 | 64.524 | 5,438.547 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,510.391 | 923.856 | 5,434.247 | 41 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,597.707 | 862.787 | 4,460.494 | 44 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,327.269 | 0.000 | 3,327.269 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 3,145.076 | 0.000 | 3,145.076 | 0 | 0 |

<!-- end measurements -->

### CUDA compilers {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

Release runs use NVRTC. To compare NVRTC, NVCC and direct PTX, run
`python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

[`kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/kernel_emit_ptx.py) · [`cuda.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/backends/cuda.py#L1128) · [`nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/nanogpt_bench.py#L848)

## PyTorch across compilers {#22-one-pytorch-function-across-compilers}

Run the same PyTorch functions through each compiler. The nanoGPT case
checks loss and gradients against eager PyTorch. The [training benchmark](#end-to-end-nanogpt-training-nvidia-a100)
also times the optimizer update.

[`torch_interop.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/torch_interop.py)

<!-- measurements torch_interop -->

### float16 dense product (1,280 × 1,280 × 1,280)

![float16 dense product (1,280 × 1,280 × 1,280)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.316 | 2.349 | 0.287 | 0.133 |
| PyTorch matmul | 0.056 | 2,058.019 | 0.154 | 2.093 |
| torch.compile | 0.103 | 2,098.693 | 0.128 | 2.152 |
| JAX (jit) | 0.162 | 2.173 | 1.323 | 0.029 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.870 | 0.114 | 86.983 | 0 | 0 |
    | Parakeet | 32-core CPU | 127.972 | 0.000 | 127.972 | 0 | 0 |

### float16 batched product (64 × 128 × 256 × 128)

![float16 batched product (64 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.329 | 0.606 | 0.102 | 0.109 |
| PyTorch matmul | 0.089 | 225.877 | 0.000 | 0.225 |
| torch.compile | 0.105 | 224.638 | 0.158 | 0.330 |
| JAX (jit) | 0.123 | 1.128 | 0.917 | 0.027 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 91.688 | 0.137 | 91.825 | 0 | 0 |
    | Parakeet | 32-core CPU | 105.368 | 0.000 | 105.368 | 0 | 0 |

### bfloat16 dense product (2,048 × 2,048 × 2,048)

![bfloat16 dense product (2,048 × 2,048 × 2,048)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.337 | 8.557 | 0.170 | 0.115 |
| PyTorch matmul | 0.166 | 19.704 | 0.130 | 0.037 |
| torch.compile | 0.217 | 19.794 | 0.125 | 0.094 |
| JAX (jit) | 0.251 | 5.971 | 1.289 | 0.026 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.433 | 0.096 | 21.528 | 0 | 0 |
    | Parakeet | 32-core CPU | 102.747 | 0.000 | 102.747 | 0 | 0 |

### bfloat16 batched product (64 × 256 × 256 × 256)

![bfloat16 batched product (64 × 256 × 256 × 256)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 1.486 | 0.035 | 0.112 |
| PyTorch matmul | 0.095 | 2.103 | 0.000 | 0.003 |
| torch.compile | 0.113 | 2.164 | 0.147 | 0.102 |
| JAX (jit) | 0.148 | 1.091 | 1.188 | 0.023 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 26.116 | 0.104 | 26.220 | 0 | 0 |
    | Parakeet | 32-core CPU | 108.040 | 0.000 | 108.040 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.625 | 2.612 | 0.003 | 0.265 |
| PyTorch eager | 0.486 | 1.614 | 0.001 | 0.002 |
| torch.compile | 0.450 | 1.280 | 1.367 | 1.582 |
| JAX (jit value_and_grad) | 0.212 | 1.972 | 0.203 | 0.071 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (compiled VJP) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (compiled VJP) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.448 | 8.251 | 7.798 | 3.348 |
| PyTorch eager | 6.875 | 7.566 | 0.008 | 0.009 |
| torch.compile | 2.847 | 3.619 | 5.374 | 4.618 |
| JAX (jit value_and_grad) | 1.205 | 15.293 | 60.139 | 0.662 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 984.108 | 984.108 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)

![PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 2.220 | 10.485 | 2.599 | 1.291 |
| PyTorch eager | 1.388 | 10.690 | 0.090 | 0.010 |
| torch.compile | 1.381 | 8.292 | 4.124 | 2.903 |
| JAX (jit) | 1.483 | 5.155 | 9.636 | 0.040 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,996.179 | 463.113 | 2,459.293 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,141.375 | 0.000 | 1,141.375 | 0 | 0 |

<!-- end measurements -->

## Bilateral filtering {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Smooth each pixel using weights based on distance and intensity.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/diverse_algorithms.py#L139) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 5.155 | 71.141 | 1.388 | 1.621 |
| Parakeet (2D comprehension) | 5.289 | 72.411 | 0.370 | 0.464 |
| PyTorch (CUDA eager) | 98.878 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.435 | — | 3.659 | — |
| JAX (CUDA jit) | 13.184 | — | 11.889 | — |
| Numba (parallel) | — | 311.862 | — | 1.161 |
| PyTorch (shifted stencil) | — | 4,555.046 | — | 4.442 |
| PyTorch (torch.compile) | — | 1,353.026 | — | 15.802 |
| JAX (jit shifted stencil) | — | 924.689 | — | 1.297 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,191.944 | 163.654 | 1,355.598 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 200.253 | 159.402 | 359.655 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,550.062 | 0.000 | 1,550.062 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 391.540 | 0.000 | 391.540 | 0 | 0 |

<!-- end measurements -->

## Sinkhorn optimal transport {#sinkhorn-optimal-transport}

Compare storing a cost matrix with recomputing distances at each iteration.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/diverse_algorithms.py#L221) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.449 | 18.025 | 2.273 | 0.490 |
| Parakeet (streaming O(N) memory) | 50.142 | 86.850 | 0.664 | 0.591 |
| PyTorch (CUDA eager) | 15.540 | — | 0.225 | — |
| PyTorch (CUDA torch.compile) | 3.324 | — | 0.688 | — |
| JAX (CUDA jit) | 5.111 | — | 0.417 | — |
| Numba (parallel online) | — | 306.265 | — | 1.645 |
| PyTorch (cdist + logsumexp) | — | 157.018 | — | 0.163 |
| PyTorch (torch.compile) | — | 55.793 | — | 1.161 |
| JAX (jit + logsumexp) | — | 87.081 | — | 0.202 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,371.781 | 877.892 | 2,249.674 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 330.994 | 273.967 | 604.960 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 466.476 | 0.000 | 466.476 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 500.402 | 0.000 | 500.402 | 0 | 0 |

<!-- end measurements -->

## Lorenz trajectories {#lorenz-63-rk4-chaotic-ode-ensemble}

Integrate independent trajectories with fourth-order Runge–Kutta.
Each trajectory keeps its own state through the time loop.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/diverse_algorithms.py#L548) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1M × 500)

![Batched RK4 Lorenz ODE (1M × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.262 | 63.503 | 0.206 | 0.219 |
| Parakeet (array expressions) | 6.728 | 63.306 | 0.359 | 0.317 |
| PyTorch (CUDA eager) | 449.433 | — | 0.468 | — |
| PyTorch (CUDA torch.compile) | 20.206 | — | 1.520 | — |
| JAX (CUDA jit) | 10.877 | — | 0.240 | — |
| Numba (parallel) | — | 368.183 | — | 0.814 |
| PyTorch (vectorized RK4) | — | 4,659.824 | — | 4.824 |
| PyTorch (torch.compile) | — | 69.745 | — | 1.605 |
| JAX (jit + fori_loop) | — | 438.180 | — | 0.495 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 106.453 | 89.458 | 195.911 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 187.052 | 158.931 | 345.983 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 152.220 | 0.000 | 152.220 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 248.065 | 0.000 | 248.065 | 0 | 0 |

<!-- end measurements -->

## Logistic regression {#l2-regularized-logistic-regression}

Gradient descent runs 50 full-batch steps with L2 regularization.
Scikit-learn runs L-BFGS to convergence.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/diverse_algorithms.py#L372) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100k × 128, 50 steps)

![L2 Logistic Regression (100k × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 7.935 | 41.286 | 0.687 | 0.295 |
| Parakeet (autodiff) | 31.821 | 45.728 | 0.613 | 1.129 |
| Parakeet (closed-form grad) | 27.441 | 40.790 | 0.450 | 0.319 |
| PyTorch (CUDA autograd) | 37.003 | — | 0.096 | — |
| PyTorch (CUDA torch.compile) | 13.195 | — | 3.383 | — |
| JAX (CUDA jit + value_and_grad) | 8.315 | — | 1.030 | — |
| NumPy (vectorized GD) | — | 168.398 | — | 0.174 |
| Numba (parallel) | — | 38.108 | — | 1.123 |
| PyTorch (autograd GD) | — | 94.521 | — | 0.135 |
| PyTorch (torch.compile) | — | 61.793 | — | 1.802 |
| JAX (jit + value_and_grad) | — | 366.756 | — | 0.458 |
| scikit-learn (L-BFGS solver) | — | 131.959 | — | 0.111 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 270.563 | 381.634 | 652.197 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 284.542 | 284.404 | 568.946 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 231.196 | 180.307 | 411.503 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 249.896 | 0.000 | 249.896 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,080.412 | 0.000 | 1,080.412 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 276.553 | 0.000 | 276.553 | 0 | 0 |

<!-- end measurements -->

## Graphs and sequences {#sparse-graph-and-sequence-dynamic-programming}

Rank graph nodes, align time series and decode hidden states.
The Viterbi check covers both the final scores and the full state sequence.

[PageRank](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/diverse_algorithms.py#L61) · [Sequence alignment](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/diverse_algorithms.py#L422) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/diverse_suite.py#L200) · [`graph_sequence_gpu.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100k nodes, 2M edges)

![Sparse graph PageRank (100k nodes, 2M edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.798 | 6.563 | 0.350 | 1.197 |
| Parakeet (comprehension) | 4.063 | 6.246 | 0.330 | 0.152 |
| JAX (sorted segment sum) | 7.855 | — | 0.204 | — |
| CuPy (CSR SpMV) | 6.454 | — | 9.777 | — |
| PyTorch (CUDA sparse CSR mm) | 3.192 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 53.882 | — | 0.058 |
| Numba (parallel) | — | 98.310 | — | 1.267 |
| PyTorch (sparse CSR mm) | — | 11.422 | — | 0.052 |
| JAX (jit segment_sum) | — | 83.396 | — | 0.146 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 230.920 | 103.978 | 334.897 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 219.085 | 96.523 | 315.608 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,024.006 | 0.000 | 1,024.006 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 142.931 | 0.000 | 142.931 | 0 | 0 |

### Batched Dynamic Time Warping (1k × 128)

![Batched Dynamic Time Warping (1k × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.646 | 1.729 | 0.388 | 0.498 |
| Parakeet (comprehension) | 0.615 | 2.121 | 0.378 | 0.148 |
| JAX (batched anti-diagonals) | 4.612 | 62.250 | 0.140 | 0.135 |
| PyTorch (CUDA anti-diagonals) | 77.582 | — | 0.101 | — |
| PyTorch (CUDA torch.compile) | 10.194 | — | 1.816 | — |
| Numba (parallel) | — | 1.761 | — | 0.724 |
| NumPy (anti-diagonal batched) | — | 551.564 | — | 0.563 |
| PyTorch (anti-diagonal batched) | — | 128.506 | — | 0.129 |
| PyTorch (torch.compile) | — | 14.209 | — | 2.486 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 196.560 | 183.568 | 380.127 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 202.264 | 168.233 | 370.497 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 493.618 | 0.000 | 493.618 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 143.185 | 0.000 | 143.185 | 0 | 0 |

### Batched HMM Viterbi (8k × 128 × 16)

![Batched HMM Viterbi (8k × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 4.013 | 2.281 | 0.516 | 0.217 |
| Parakeet (comprehension) | 4.025 | 2.300 | 0.534 | 0.222 |
| JAX (jit + lax.scan) | 4.461 | 88.328 | 0.342 | 0.162 |
| PyTorch (CUDA batched vectorized) | 15.272 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.263 | — | 1.308 | — |
| NumPy (batched vectorized) | — | 2,150.580 | — | 2.163 |
| Numba (parallel) | — | 6.701 | — | 1.080 |
| PyTorch (batched vectorized) | — | 102.602 | — | 0.100 |
| PyTorch (torch.compile) | — | 69.671 | — | 0.873 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 232.599 | 270.989 | 503.587 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 239.592 | 282.774 | 522.367 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 207.671 | 0.000 | 207.671 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 215.958 | 0.000 | 215.958 | 0 | 0 |

<!-- end measurements -->

## Scientific computing {#scientific-computing-numba-benchmark-suite-32-core-cpu}

These six kernels cover pricing, fractals, particle forces, diffusion, smoothing and clustering.

[Kernels](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/scientific_suite.py#L56) · [Comparisons](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/scientific_suite.py#L473)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20M float64)

![Black-Scholes Option Pricing (20M float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.948 | 47.647 | 2.391 | 1.723 |
| Parakeet (comprehension) | 0.939 | 52.628 | 0.192 | 0.178 |
| Parakeet (elementwise map) | 0.942 | 47.639 | 0.192 | 0.164 |
| PyTorch (eager) | 7.552 | 591.947 | 0.079 | 0.642 |
| PyTorch (torch.compile) | 1.005 | 26.280 | 3.361 | 2.452 |
| JAX (jit) | 1.144 | 47.679 | 0.219 | 0.118 |
| NumPy (broadcast) | — | 1,854.832 | — | 1.851 |
| Numba (parallel) | — | 50.710 | — | 0.815 |
| Numba (1T) | — | 907.626 | — | 1.113 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,254.808 | 103.403 | 2,358.211 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 87.591 | 98.333 | 185.925 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 87.879 | 97.748 | 185.627 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,527.855 | 0.000 | 1,527.855 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 131.512 | 0.000 | 131.512 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 122.850 | 0.000 | 122.850 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.253 | 54.628 | 0.178 | 0.057 |
| Parakeet (comprehension) | 1.395 | 54.477 | 0.224 | 0.147 |
| PyTorch (eager) | 345.099 | 14,196.422 | 0.378 | 14.415 |
| PyTorch (torch.compile) | 58.932 | 3,818.044 | 0.734 | 4.517 |
| JAX (jit) | 62.240 | 1,638.240 | 0.158 | 1.661 |
| NumPy (vectorized) | — | 30,498.573 | — | 30.548 |
| Numba (parallel) | — | 128.192 | — | 0.599 |
| Numba (1T) | — | 1,658.812 | — | 1.824 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 83.582 | 88.178 | 171.760 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 133.859 | 83.992 | 217.851 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 89.228 | 0.000 | 89.228 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.376 | 2.627 | 0.368 | 0.003 |
| Parakeet (array expressions) | 0.387 | 5.545 | 0.358 | 0.136 |
| Parakeet (comprehension) | 0.435 | 5.495 | 0.358 | 0.144 |
| PyTorch (eager) | 16.936 | 2,323.845 | 0.033 | 2.316 |
| PyTorch (torch.compile) | 1.789 | 75.527 | 7.567 | 3.779 |
| JAX (jit) | 2.084 | 4,109.287 | 0.241 | 4.124 |
| NumPy (broadcast) | — | 7,600.420 | — | 7.600 |
| Numba (parallel) | — | 16.296 | — | 0.427 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 136.998 | 224.545 | 361.543 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 138.757 | 213.133 | 351.890 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 154.760 | 196.743 | 351.503 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 127.311 | 0.000 | 127.311 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 136.117 | 0.000 | 136.117 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.965 | 2.772 | 0.363 | 0.212 |
| Parakeet (per-cell loop) | 2.119 | 2.744 | 0.318 | 0.190 |
| Parakeet (comprehension) | 2.167 | 2.918 | 0.328 | 0.193 |
| PyTorch (eager) | 8.228 | 246.797 | 0.009 | 0.245 |
| PyTorch (torch.compile) | 1.711 | 5.061 | 0.702 | 0.757 |
| JAX (jit) | 8.932 | 333.691 | 0.099 | 0.386 |
| NumPy (slicing) | — | 538.063 | — | 0.616 |
| Numba (parallel) | — | 5.605 | — | 0.435 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 160.406 | 193.938 | 354.344 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 154.968 | 155.020 | 309.988 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 160.152 | 160.270 | 320.422 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 201.246 | 0.000 | 201.246 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 183.669 | 0.000 | 183.669 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 186.757 | 0.000 | 186.757 | 0 | 0 |

### Exponential Moving Average Scan (40M float32)

![Exponential Moving Average Scan (40M float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.174 | 15.303 | 0.300 | 0.008 |
| Parakeet (SciPy lfilter) | 2.170 | 16.928 | 0.313 | 0.126 |
| PyTorch (parallel scan) | 2.103 | 44.337 | 0.079 | 0.038 |
| PyTorch (torch.compile) | 1.502 | 20.175 | 1.581 | 1.482 |
| JAX (associative_scan) | 3.760 | 86.154 | 1.789 | 0.629 |
| SciPy (lfilter) | — | 221.669 | — | 0.221 |
| Numba (1T) | — | 153.997 | — | 0.262 |
| Numba (parallel) | — | 103.382 | — | 0.999 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 92.427 | 200.859 | 293.287 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 104.282 | 201.604 | 305.886 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 113.047 | 0.000 | 113.047 | 0 | 0 |

### K-Means Lloyd Step (1M × 32, K = 64)

![K-Means Lloyd Step (1M × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.907 | 27.915 | 0.723 | 0.301 |
| Parakeet (comprehension) | 2.890 | 30.222 | 0.789 | 0.282 |
| PyTorch (cdist + scatter) | 4.908 | 182.768 | 0.029 | 0.190 |
| PyTorch (torch.compile) | 2.067 | 132.140 | 1.970 | 1.722 |
| JAX (jit) | 4.927 | 41.087 | 0.590 | 0.093 |
| NumPy (matmul + add.at) | — | 685.235 | — | 0.683 |
| Numba (parallel) | — | 51.081 | — | 2.295 |
| scikit-learn (KMeans, 1 iter) | — | 156.829 | — | 0.175 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 320.711 | 389.140 | 709.851 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 322.685 | 453.364 | 776.050 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 257.018 | 0.000 | 257.018 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 249.251 | 0.000 | 249.251 | 0 | 0 |

<!-- end measurements -->

## Nested pooling {#18-nested-csr-log-pooling-and-gradient}

Compute a pooled objective and the gradient of each packed score. NumPy supplies a float64 reference.

[`segmented_normalization.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/segmented_normalization.py)

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.639 | 1.321 | 1.458 | 1.206 |
| Parakeet (NumPy np.maximum.at + np.add.at) | 10.060 | 12.458 | 0.689 | 0.464 |
| JAX jit (sorted segment reductions) | 1.223 | 43.686 | 0.452 | 0.273 |
| PyTorch (scatter_reduce + autograd) | 1.662 | 38.249 | 0.135 | 0.050 |
| Numba (parallel) | — | 7.717 | — | 1.543 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,158.030 | 272.185 | 1,430.215 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | A100 | 323.055 | 345.584 | 668.639 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,065.512 | 0.000 | 1,065.512 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | 32-core CPU | 436.024 | 0.000 | 436.024 | 0 | 0 |

<!-- end measurements -->

## 3D wavefronts {#19-n-dimensional-causal-wavefronts}

Each cell depends on three earlier neighbors. A serial float64 calculation
checks the final value and its directional derivative.

[`wavefront_stencils.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/wavefront_stencils.py)

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.105 | 3.709 | 0.327 | 0.006 |
| Parakeet (nested loop) | 6.512 | 6.725 | 0.362 | 0.276 |
| JAX jit (rolling hyperplane JVP) | 4.950 | 34.656 | 0.159 | 0.128 |
| PyTorch (rolling hyperplane JVP) | 238.766 | 190.210 | 0.239 | 0.188 |
| Numba (parallel wavefront JVP) | — | 7.330 | — | 0.011 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 160.531 | 152.628 | 313.159 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 201.211 | 145.662 | 346.874 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 265.290 | 0.000 | 265.290 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.401 | 2.499 | 0.362 | 0.003 |
| Parakeet (nested loop) | 3.745 | 5.409 | 0.312 | 0.238 |
| JAX jit (rolling hyperplanes) | 5.710 | 10.575 | 0.173 | 0.120 |
| PyTorch (rolling hyperplanes) | 120.018 | 94.984 | 0.219 | 0.100 |
| Numba (parallel wavefront) | — | 4.442 | — | 0.996 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 138.602 | 195.400 | 334.002 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 172.477 | 128.563 | 301.040 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 230.280 | 0.000 | 230.280 | 0 | 0 |

<!-- end measurements -->

## Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

Native inputs include conversion. Prepacked inputs start as arrays.
Salmon includes startup and file I/O. Isovar starts with host reads and
returns results to the host. OpenVax starts with preconstructed reads.

[`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/bio_algorithms.py#L192) · [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/bio_gallery.py#L152) · [`bio_extended.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/bio_extended.py#L85) · [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/patro_longread_rna.py#L329) · [`isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/examples/isovar_assembly.py#L698) · [`bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/bio_head_to_head.py#L157) · [`isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (800 × 128 bp)

![Affine-gap Gotoh scores (800 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 10.351 | 1.217 | 0.497 | 0.254 |
| Parakeet (full traceback) | 40.624 | 2.320 | 0.804 | 0.381 |
| Parakeet (Biotite sequences to score) | 20.144 | 8.347 | 0.551 | 0.351 |
| CuPy RawKernel (Gotoh affine DP) | 5.029 | — | 0.105 | — |
| Biopython (C PairwiseAligner) | — | 52.994 | — | 0.053 |
| Biotite (Cython align_optimal) | — | 89.989 | — | 0.089 |
| parasail (C SIMD) | — | 39.338 | — | 0.040 |
| Numba (parallel) | — | 1.152 | — | 1.005 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 302.028 | 178.075 | 480.103 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 555.271 | 186.487 | 741.758 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 336.498 | 185.622 | 522.120 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 249.982 | 0.000 | 249.982 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 374.518 | 0.000 | 374.518 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 337.441 | 0.000 | 337.441 | 0 | 0 |

### Edit distance (4k × 256 bp)

![Edit distance (4k × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.733 | 0.768 | 0.562 | 1.702 |
| Parakeet (naive DP) | 25.505 | 10.278 | 0.336 | 0.148 |
| Parakeet (list[str] to result) | 3.782 | 2.120 | 0.583 | 0.241 |
| Parakeet (pandas Arrow strings to result) | 2.880 | 1.084 | 0.280 | 0.182 |
| CuPy RawKernel (Myers 64-bit) | 0.263 | — | 0.160 | — |
| edlib (C++ Myers) | — | 25.032 | — | 0.025 |
| rapidfuzz (C++ SIMD) | — | 19.121 | — | 0.019 |
| Numba (parallel) | — | 0.522 | — | 1.512 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 203.657 | 186.391 | 390.049 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 171.909 | 132.531 | 304.441 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 358.393 | 211.746 | 570.139 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 267.276 | 1.446 | 268.722 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 1,562.879 | 0.000 | 1,562.879 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 134.706 | 0.000 | 134.706 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 236.078 | 0.000 | 236.078 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 177.516 | 0.000 | 177.516 | 0 | 0 |

### 2,048-bit Tanimoto 1-NN (512 × 32,768)

![2,048-bit Tanimoto 1-NN (512 × 32,768)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.879 | 3.486 | 0.739 | 0.301 |
| Parakeet (NumPy bitwise_count) | 1.425 | 5.526 | 1.495 | 0.288 |
| PyTorch (float32) | 5.486 | 55.345 | 0.136 | 0.091 |
| PyTorch (torch.compile float32) | 4.992 | 32.201 | 3.461 | 2.306 |
| JAX (jit float32) | 0.965 | 59.180 | 1.607 | 0.127 |
| RDKit (C++ BulkTanimoto) | — | 2,162.127 | — | 2.159 |
| Numba (parallel) | — | 16.918 | — | 0.901 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 158.567 | 571.985 | 730.552 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 169.402 | 1,313.516 | 1,482.918 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 295.062 | 0.000 | 295.062 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 277.309 | 0.000 | 277.309 | 0 | 0 |

### Batched Kabsch 3D RMSD (16k × 128 CA)

![Batched Kabsch 3D RMSD (16k × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 2.112 | 2.040 | 3.057 | 1.689 |
| Parakeet (comprehension) | 3.789 | 2.265 | 3.308 | 0.690 |
| Parakeet (Biotite atoms to result) | 8.420 | 2.832 | 3.061 | 0.656 |
| PyTorch (batched SVD) | 11.159 | 210.073 | 0.894 | 0.092 |
| JAX (jit batched SVD) | 9.497 | 15.821 | 0.886 | 0.153 |
| NumPy (batched SVD) | — | 233.058 | — | 0.231 |
| Biotite (batched f32) | — | 218.008 | — | 0.218 |
| Numba (parallel) | — | 11.994 | — | 3.379 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 393.372 | 2,650.944 | 3,044.315 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 405.883 | 2,887.353 | 3,293.235 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 394.917 | 2,629.399 | 3,024.317 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,684.600 | 0.000 | 1,684.600 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 685.026 | 0.000 | 685.026 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 650.566 | 0.000 | 650.566 | 0 | 0 |

### 6-channel BAM pileup (8M reads)

![6-channel BAM pileup (8M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 1.152 | 11.780 | 0.381 | 0.170 |
| Parakeet (NumPy np.add.at) | 0.738 | 25.090 | 0.259 | 0.170 |
| PyTorch (scatter_add) | 0.908 | 72.042 | 0.007 | 0.070 |
| JAX (jit scatter) | 1.101 | 88.915 | 0.064 | 0.123 |
| NumPy (6× bincount) | — | 281.354 | — | 0.281 |
| Numba (1T) | — | 91.249 | — | 0.299 |
| Numba (parallel) | — | 21.106 | — | 1.803 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 172.839 | 199.705 | 372.544 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 119.846 | 132.244 | 252.091 | 1 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 148.821 | 0.000 | 148.821 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 139.817 | 0.000 | 139.817 | 0 | 0 |

### Backbone Ramachandran dihedrals (2k × 256)

![Backbone Ramachandran dihedrals (2k × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.163 | 2.476 | 0.316 | 0.156 |
| Parakeet (comprehension) | 0.171 | 1.497 | 0.444 | 0.182 |
| Parakeet (array expressions) | 0.995 | 2.476 | 1.202 | 1.178 |
| Parakeet (Biotite atoms to result) | 7.828 | 3.331 | 1.956 | 0.960 |
| PyTorch (vectorized) | 0.767 | 253.734 | 0.007 | 0.244 |
| PyTorch (torch.compile) | 0.260 | 1.891 | 1.913 | 1.592 |
| JAX (jit) | 0.743 | 16.202 | 0.330 | 0.103 |
| NumPy (broadcast) | — | 189.654 | — | 0.200 |
| Biotite (dihedral) | — | 164.514 | — | 0.172 |
| Numba (parallel) | — | 1.422 | — | 0.806 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 181.629 | 126.634 | 308.263 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 275.927 | 159.687 | 435.613 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 801.278 | 383.083 | 1,184.361 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,383.937 | 545.133 | 1,929.070 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 149.836 | 0.000 | 149.836 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 176.674 | 0.000 | 176.674 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,165.974 | 0.000 | 1,165.974 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 950.413 | 0.000 | 950.413 | 0 | 0 |

### C-alpha contact map (8,192 atoms, d < 8 Å)

![C-alpha contact map (8,192 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.508 | 0.846 | 1.475 | 0.325 |
| Parakeet (comprehension) | 3.404 | 2.555 | 0.327 | 0.112 |
| Parakeet (pair filter) | 3.208 | 5.569 | 0.440 | 0.106 |
| Parakeet (Biotite atoms to result) | 6.851 | 4.693 | 0.355 | 0.148 |
| PyTorch (cdist + nonzero) | 3.508 | 140.647 | 0.042 | 0.140 |
| JAX (jit pairwise + nonzero) | 24.134 | 768.065 | 1.276 | 0.834 |
| SciPy (cKDTree.query_pairs) | — | 9.833 | — | 0.012 |
| Biotite (CellList) | — | 27.080 | — | 0.031 |
| Numba (parallel O(N^2)) | — | 16.223 | — | 1.012 |
| SciPy (cdist full matrix) | — | 423.162 | — | 0.426 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 501.084 | 958.011 | 1,459.095 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 158.307 | 160.157 | 318.464 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 176.123 | 253.881 | 430.004 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 178.101 | 163.994 | 342.095 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 319.953 | 0.000 | 319.953 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 106.751 | 0.000 | 106.751 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 97.311 | 0.000 | 97.311 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 132.686 | 0.000 | 132.686 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 1.892 | 2.178 | 0.352 | 0.139 |
| Parakeet (read comprehension) | 2.846 | 2.821 | 0.502 | 0.164 |
| Parakeet (FASTQ text pairs to result) | 7.889 | 8.035 | 0.339 | 0.149 |
| CuPy RawKernel (rolling 21-mer) | 0.681 | — | 1.221 | — |
| Numba (parallel rolling) | — | 94.427 | — | 3.261 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 174.898 | 169.390 | 344.288 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 221.918 | 271.038 | 492.956 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 192.236 | 132.185 | 324.420 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 133.991 | 0.000 | 133.991 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 157.433 | 0.000 | 157.433 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 136.864 | 0.000 | 136.864 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.453 | 0.420 | 0.851 | 0.359 |
| Parakeet (list[str] to result) | 8.371 | 1.353 | 0.240 | 0.157 |
| CuPy RawKernel (unitig scoring) | 3.324 | — | 0.225 | — |
| Numba (same unitig scoring, parallel) | — | 11.999 | — | 0.009 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 463.435 | 364.464 | 827.898 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 100.566 | 124.457 | 225.023 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 351.877 | 0.000 | 351.877 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 152.435 | 0.000 | 152.435 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.396 | 3.087 | 0.834 | 0.408 |
| Parakeet (k-mer + EM) | 13.654 | 16.994 | 0.670 | 0.384 |
| Parakeet (list[str] to abundance) | 28.495 | 15.226 | 0.863 | 0.473 |
| CuPy RawKernel (rolling EC + EM) | 4.730 | — | 1.161 | — |
| Numba (parallel EC + EM) | — | 9.230 | — | 3.805 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 583.884 | 223.656 | 807.540 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 438.534 | 153.436 | 591.969 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 630.691 | 180.331 | 811.022 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 399.694 | 0.000 | 399.694 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 363.439 | 0.000 | 363.439 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 450.342 | 0.000 | 450.342 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)

![Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 29.910 | 1.293 | 3.442 | 1.970 |
| Parakeet (joint pipeline) | 24.222 | 1.285 | 1.616 | 1.356 |
| CuPy RawKernel (partition + assemble + translate) | 8.810 | — | 0.424 | — |
| Numba (parallel, 32T) | — | 41.965 | — | 10.046 |
| isovar (openvax Python) | — | 8,309.051 | — | 8.407 |
| Python (pure reference) | — | 1,881.427 | — | 1.877 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,161.027 | 835.670 | 2,996.697 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,023.878 | 534.057 | 1,557.935 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,815.484 | 0.000 | 1,815.484 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,345.010 | 0.000 | 1,345.010 | 0 | 0 |

<!-- end measurements -->

## Packed sequences {#21-sub-byte-sequence-indexing}

Gather two-bit codes from a byte buffer with a three-item offset. An unpacked reference checks every code.

[`packed_sequences.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/packed_sequences.py)

<!-- measurements packed_sequences -->

### 2-bit gather (≈16.78M indices from 33M symbols)

![2-bit gather (≈16.78M indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.360 | 3.468 | 1.164 | 0.939 |
| Parakeet (plain indexing) | 0.356 | 3.596 | 0.144 | 0.087 |
| Parakeet (comprehension) | 0.395 | 2.156 | 0.084 | 0.081 |
| JAX jit (packed gather) | 0.397 | 6.519 | 0.102 | 0.059 |
| PyTorch (packed gather) | 1.635 | 74.201 | 0.090 | 0.078 |
| PyTorch (torch.compile) | 0.280 | 2.320 | 3.165 | 2.018 |
| Numba (parallel) | — | 2.014 | — | 0.497 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,079.264 | 59.825 | 1,139.089 | 0 | 0 |
    | Parakeet (plain indexing) | A100 | 84.462 | 55.598 | 140.060 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 80.142 | 0.339 | 80.482 | 1 | 0 |
    | Parakeet | 32-core CPU | 799.607 | 0.000 | 799.607 | 0 | 0 |
    | Parakeet (plain indexing) | 32-core CPU | 80.877 | 0.000 | 80.877 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 76.468 | 0.000 | 76.468 | 0 | 0 |

<!-- end measurements -->

## Sparse products and alignment coverage {#24-sparse-products-and-alignment-coverage}

Normalize sparse rows and multiply by 64 feature columns, or count aligned
bases after filtering reads. Arrow timings include validation and transfer.

[`columnar_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/columnar_inputs.py)

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (131,072 rows × 64 features)

![Row-normalized sparse product (131,072 rows × 64 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 2.703 | 4.792 | 0.422 | 0.175 |
| Parakeet (CSR comprehension) | 14.172 | 17.970 | 0.553 | 0.178 |
| CuPy sparse | 6.229 | — | 0.895 | — |
| PyTorch (sparse CSR) | 1.249 | 8.859 | 0.080 | 0.050 |
| JAX (jit segment_sum) | 11.404 | 319.523 | 0.126 | 0.325 |
| SciPy sparse | — | 330.732 | — | 0.350 |
| Numba (parallel) | — | 4.566 | — | 1.114 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 254.936 | 157.672 | 412.608 | 0 | 0 |
    | Parakeet (CSR comprehension) | A100 | 287.210 | 242.915 | 530.125 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 165.817 | 0.000 | 165.817 | 0 | 0 |
    | Parakeet (CSR comprehension) | 32-core CPU | 155.184 | 0.000 | 155.184 | 0 | 0 |

### Aligned-base coverage (262,144 records × 524,288 positions)

![Aligned-base coverage (262,144 records × 524,288 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 1.912 | 3.632 | 0.403 | 0.201 |
| Parakeet (NumPy arrays) | 2.978 | 3.121 | 0.852 | 0.301 |
| CuPy | 4.154 | — | 1.851 | — |
| Parakeet (Arrow batch to result) | 26.935 | 18.737 | 0.032 | 0.027 |
| PyTorch (eager) | 1.235 | 5.355 | 0.114 | 0.009 |
| JAX (jit) | 0.396 | 11.088 | 0.398 | 0.177 |
| NumPy | — | 23.644 | — | 0.032 |
| Numba (parallel) | — | 13.053 | — | 1.385 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 169.922 | 223.893 | 393.815 | 1 | 0 |
    | Parakeet (NumPy arrays) | A100 | 462.191 | 370.610 | 832.800 | 0 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 192.224 | 0.000 | 192.224 | 0 | 0 |
    | Parakeet (NumPy arrays) | 32-core CPU | 291.623 | 0.000 | 291.623 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Molecular workloads {#26-periodic-atomistic-and-molecular-workloads}

Find periodic neighbors in an argon lattice, then differentiate energies
on a fixed neighbor list. Fingerprint search runs separately on resident
data and on SMILES strings.

[`atomistic_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (4,096 atoms)

![Periodic neighbors (4,096 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.563 | 8.485 | 2.273 | 1.381 |
| CuPy | 6.335 | — | 1.829 | — |
| PyTorch (eager) | 6.341 | 297.468 | 0.185 | 0.299 |
| JAX (jit) | 8.089 | 307.196 | 2.145 | 0.841 |
| NumPy | — | 1,115.667 | — | 1.100 |
| Numba (parallel) | — | 5.548 | — | 1.698 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,712.541 | 518.351 | 2,230.892 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,228.757 | 0.000 | 1,228.757 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.432 | 0.529 | 1.805 | 0.234 |
| Parakeet (NumPy + value_and_grad) | 0.431 | 0.523 | 0.227 | 0.240 |
| CuPy | 0.586 | — | 1.087 | — |
| PyTorch (autograd) | 1.120 | 2.283 | 0.115 | 0.005 |
| JAX (jit value_and_grad) | 0.178 | 1.370 | 0.224 | 0.129 |
| NumPy | — | 12.155 | — | 0.015 |
| Numba (parallel) | — | 0.061 | — | 1.350 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,436.250 | 359.840 | 1,796.091 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | A100 | 217.644 | 1.690 | 219.333 | 6 | 0 |
    | Parakeet | 32-core CPU | 228.567 | 0.000 | 228.567 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | 32-core CPU | 235.539 | 0.000 | 235.539 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 0.358 | 0.329 | 0.188 |
| Parakeet (NumPy np.add.at) | 0.219 | 0.381 | 0.279 | 0.171 |
| CuPy | 0.340 | — | 0.339 | — |
| PyTorch (eager) | 0.248 | 0.953 | 0.011 | 0.001 |
| PyTorch (torch.compile) | 0.078 | 0.098 | 3.971 | 2.211 |
| JAX (jit) | 0.135 | 1.254 | 0.090 | 0.047 |
| NumPy | — | 7.772 | — | 0.010 |
| Numba (parallel) | — | 0.058 | — | 0.625 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 171.099 | 150.011 | 321.110 | 2 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 151.298 | 120.091 | 271.389 | 3 | 0 |
    | Parakeet | 32-core CPU | 184.437 | 0.000 | 184.437 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 166.736 | 0.000 | 166.736 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.464 | 1.045 | 0.575 | 0.360 |
| Parakeet (NumPy np.add.at + value_and_grad) | 0.473 | 0.946 | 0.539 | 0.366 |
| CuPy | 0.986 | — | 0.002 | — |
| PyTorch (autograd) | 1.376 | 3.384 | 0.002 | 0.010 |
| JAX (jit value_and_grad) | 0.194 | 2.733 | 0.199 | 0.078 |
| NumPy | — | 23.012 | — | 0.026 |
| Numba (parallel) | — | 0.125 | — | 1.101 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 313.827 | 250.360 | 564.188 | 2 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | A100 | 286.212 | 242.850 | 529.062 | 6 | 0 |
    | Parakeet | 32-core CPU | 354.788 | 0.000 | 354.788 | 0 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | 32-core CPU | 360.548 | 0.000 | 360.548 | 0 | 0 |

### Graph message passing (8,192 mols × 64 features)

![Graph message passing (8,192 mols × 64 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.213 | 4.808 | 0.372 | 0.136 |
| Parakeet (NumPy np.add.at) | 0.321 | 1.332 | 0.245 | 0.132 |
| CuPy | 0.180 | — | 0.346 | — |
| PyTorch (eager) | 0.144 | 0.570 | 0.002 | 0.002 |
| PyTorch (torch.compile) | 0.121 | 0.966 | 0.718 | 0.724 |
| JAX (jit) | 0.276 | 1.738 | 1.625 | 0.054 |
| NumPy | — | 39.807 | — | 0.044 |
| Numba (parallel) | — | 64.823 | — | 2.588 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 141.000 | 137.056 | 278.056 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 126.611 | 110.555 | 237.166 | 1 | 0 |
    | Parakeet | 32-core CPU | 126.221 | 0.000 | 126.221 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 126.846 | 0.000 | 126.846 | 0 | 0 |

### Resident fingerprint query (65,536 molecules)

![Resident fingerprint query (65,536 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.108 | 0.120 | 0.197 | 0.090 |
| Parakeet (NumPy bitwise_count) | 0.107 | 0.118 | 0.200 | 0.090 |
| RDKit bulk (CPU) | 8.893 | 6.137 | 0.010 | 0.007 |
| PyTorch (LUT popcount) | 1.375 | 65.326 | 0.028 | 0.056 |
| PyTorch (torch.compile) | 0.107 | 3.059 | 0.776 | 0.953 |
| JAX (jit popcount) | 0.168 | 0.167 | 0.073 | 0.054 |
| Numba (parallel) | — | 5.998 | — | 0.522 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 88.170 | 103.816 | 191.986 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 90.719 | 105.087 | 195.806 | 0 | 0 |
    | Parakeet | 32-core CPU | 87.164 | 0.000 | 87.164 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 87.833 | 0.000 | 87.833 | 0 | 0 |

### SMILES to fingerprint similarities (1,024 molecules)

![SMILES to fingerprint similarities (1,024 molecules)](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.813 | 30.284 | 0.052 | 0.031 |
| RDKit parse and bulk (CPU) | 30.344 | 19.491 | 0.031 | 0.020 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## DataFrames and Python records {#tabular-pandas-and-idiomatic-python-styles}

Direct pandas calls include input conversion and device transfer.
Prepacked inputs already reside on the target device. Alignment checks
include unmatched rows.

[`pandas.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/parakeet/pandas.py) · [`pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/pandas_suite.py#L288)

<!-- measurements pandas -->

### Salary statistics by department (5M rows, 64 groups)

![Salary statistics by department (5M rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.493 | 2.133 | 0.480 | 1.000 |
| Parakeet (pandas, dense keys) | 0.669 | 3.313 | 0.418 | 0.348 |
| Parakeet (SeriesGroupBy .agg) | 0.672 | 2.089 | 0.169 | 0.197 |
| Parakeet (pandas, dynamic keys) | 2.316 | 3.619 | 0.759 | 0.404 |
| Parakeet (direct pd.DataFrame) | 21.799 | 4.876 | 0.416 | 0.263 |
| cuDF (GPU) | 11.080 | — | 0.121 | — |
| pandas (eager) | — | 145.604 | — | 0.153 |
| Polars | — | 19.369 | — | 0.040 |
| DuckDB | — | 6.488 | — | 0.011 |
| Numba (parallel) | — | 17.971 | — | 1.861 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 204.083 | 249.505 | 453.587 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 155.586 | 254.588 | 410.175 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 159.746 | 1.604 | 161.349 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 366.668 | 374.116 | 740.784 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 373.562 | 5.399 | 378.961 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 856.900 | 0.000 | 856.900 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 340.777 | 0.000 | 340.777 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 189.550 | 0.000 | 189.550 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 391.774 | 0.000 | 391.774 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 253.695 | 0.000 | 253.695 | 0 | 0 |

### Multi-Key GroupBy (5M rows, 512 groups)

![Multi-Key GroupBy (5M rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.594 | 6.504 | 1.896 | 1.507 |
| Parakeet (direct pd.DataFrame) | 30.502 | 7.125 | 1.337 | 0.009 |
| cuDF (GPU) | 7.873 | — | 0.016 | — |
| pandas (eager) | — | 201.752 | — | 0.207 |
| Polars | — | 22.812 | — | 0.027 |
| DuckDB | — | 6.076 | — | 0.008 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,502.137 | 362.322 | 1,864.459 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,271.274 | 7.364 | 1,278.637 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,485.726 | 0.000 | 1,485.726 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Left Join + Sort + Top-50 (2M rows, string col)

![Left Join + Sort + Top-50 (2M rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.558 | 2.622 | 0.777 | 0.315 |
| Parakeet (direct pd.DataFrame) | 12.621 | 4.990 | 0.477 | 0.293 |
| cuDF (GPU) | 17.538 | — | 0.053 | — |
| pandas (eager) | — | 63.764 | — | 0.072 |
| Polars | — | 20.440 | — | 0.045 |
| DuckDB | — | 6.629 | — | 0.008 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 439.164 | 316.467 | 755.631 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 441.838 | 5.141 | 446.978 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 305.961 | 0.000 | 305.961 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 281.363 | 0.000 | 281.363 | 0 | 0 |

### merge_asof Backward Join (2M × 2M)

![merge_asof Backward Join (2M × 2M)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.348 | 4.301 | 0.192 | 0.132 |
| Parakeet (direct pd.DataFrame) | 22.656 | 4.872 | 0.150 | 0.006 |
| pandas (eager) | — | 41.113 | — | 0.048 |
| Polars | — | 21.060 | — | 0.029 |
| DuckDB | — | 35.320 | — | 0.061 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 102.237 | 83.220 | 185.457 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 102.603 | 0.517 | 103.120 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 123.721 | 0.000 | 123.721 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5M rows)

![Time-Series Rolling + EWM + Returns (5M rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.928 | 3.489 | 0.986 | 0.545 |
| Parakeet (direct pd.Series) | 34.527 | 3.911 | 0.674 | 0.542 |
| cuDF (GPU) | 9.916 | — | 0.076 | — |
| pandas (eager) | — | 212.093 | — | 0.208 |
| Polars | — | 101.949 | — | 0.141 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 558.779 | 413.105 | 971.884 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 555.321 | 4.505 | 559.827 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 534.095 | 0.000 | 534.095 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 533.440 | 0.000 | 533.440 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5M rows)

![EWM(span=19) Mean/Std + Expanding (5M rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.026 | 8.339 | 1.179 | 0.493 |
| Parakeet (direct pd.Series) | 44.399 | 9.717 | 0.735 | 0.484 |
| cuDF (GPU) | 18.519 | — | 4.426 | — |
| pandas (eager) | — | 348.416 | — | 0.343 |
| Polars | — | 69.042 | — | 0.079 |
| Numba (1T) | — | 79.897 | — | 0.412 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 574.344 | 583.275 | 1,157.619 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 578.438 | 5.856 | 584.293 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 474.742 | 0.000 | 474.742 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 467.526 | 0.000 | 467.526 | 0 | 0 |

### String .str Pipeline (1M rows, 4 ops)

![String .str Pipeline (1M rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.463 | 1.228 | 0.243 | 0.109 |
| Parakeet (direct pd.Series Arrow) | 10.565 | 1.435 | 0.146 | 0.093 |
| cuDF (GPU) | 2.313 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.717 | — | 0.094 |
| pandas (eager, pyarrow str) | — | 90.973 | — | 0.102 |
| Polars | — | 103.155 | — | 0.114 |
| PyArrow (compute) | — | 83.449 | — | 0.086 |
| DuckDB | — | 82.020 | — | 0.082 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 119.828 | 116.422 | 236.250 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 127.467 | 0.832 | 128.299 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 104.988 | 0.000 | 104.988 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 87.985 | 0.000 | 87.985 | 0 | 0 |

### Clean + Clip + Between + Rank (2M rows, 10% nulls)

![Clean + Clip + Between + Rank (2M rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.715 | 8.680 | 0.582 | 0.183 |
| Parakeet (direct pd.Series Float64) | 19.996 | 12.130 | 0.249 | 0.137 |
| cuDF (GPU) | 8.574 | — | 0.020 | — |
| pandas (eager) | — | 301.400 | — | 0.306 |
| Polars | — | 66.868 | — | 0.084 |
| DuckDB | — | 112.613 | — | 0.159 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 202.061 | 369.021 | 571.082 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 202.530 | 2.547 | 205.077 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 164.767 | 0.000 | 164.767 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 120.919 | 0.000 | 120.919 | 0 | 0 |

### cut Binning + GroupBy (5M rows, 10 bins)

![cut Binning + GroupBy (5M rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.602 | 8.148 | 0.351 | 0.147 |
| Parakeet (direct pd.DataFrame) | 18.133 | 8.294 | 0.214 | 0.144 |
| cuDF (GPU) | 11.637 | — | 0.595 | — |
| pandas (eager) | — | 228.217 | — | 0.228 |
| Polars | — | 263.892 | — | 0.287 |
| DuckDB | — | 11.409 | — | 0.013 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 186.267 | 157.776 | 344.044 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 187.020 | 0.895 | 187.914 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 136.905 | 0.000 | 136.905 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 131.685 | 0.000 | 131.685 | 0 | 0 |

### Portfolio valuation (20M positions)

![Portfolio valuation (20M positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet ([`@par.record`](api.md#parakeet.record) class) | 0.477 | 4.312 | 0.188 | 0.131 |
| Parakeet (Python @dataclass) | 0.479 | 3.353 | 0.094 | 0.121 |
| PyTorch (eager) | 2.714 | 105.332 | 0.047 | 0.121 |
| PyTorch (torch.compile) | 0.401 | 3.393 | 3.512 | 2.036 |
| JAX (jit) | 0.511 | 6.379 | 0.445 | 0.043 |
| Python class + NumPy (eager) | — | 347.538 | — | 0.361 |
| Numba (parallel) | — | 7.518 | — | 0.382 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | A100 | 87.819 | 94.059 | 181.878 | 0 | 0 |
    | Parakeet (Python @dataclass) | A100 | 87.876 | 0.471 | 88.348 | 1 | 0 |
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | 32-core CPU | 121.130 | 0.000 | 121.130 | 0 | 0 |
    | Parakeet (Python @dataclass) | 32-core CPU | 114.661 | 0.000 | 114.661 | 0 | 0 |

### Idiomatic GC-Content (200M DNA bases)

![Idiomatic GC-Content (200M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.880 | 8.043 | 0.168 | 0.104 |
| Parakeet (Alphabet LUT) | 0.902 | 5.085 | 0.152 | 0.124 |
| Parakeet (loop) | 0.414 | 2.532 | 0.180 | 0.115 |
| PyTorch (eager) | 3.750 | 178.306 | 0.059 | 0.173 |
| PyTorch (torch.compile) | 0.387 | 37.425 | 0.417 | 0.802 |
| JAX (jit) | 0.357 | 196.637 | 0.252 | 0.166 |
| NumPy (broadcast) | — | 218.757 | — | 0.226 |
| Numba (parallel) | — | 1.556 | — | 0.350 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 81.585 | 80.715 | 162.300 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 72.813 | 75.466 | 148.279 | 0 | 0 |
    | Parakeet (loop) | A100 | 85.655 | 89.412 | 175.068 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 93.563 | 0.000 | 93.563 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 118.205 | 0.000 | 118.205 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 109.390 | 0.000 | 109.390 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.413 | 0.974 | 1.652 | 0.823 |
| Parakeet (native pandas inputs) | 4.764 | 1.142 | 0.006 | 0.001 |
| cuDF (GPU) | 24.243 | — | 0.028 | — |
| pandas (eager) | — | 2.973 | — | 0.004 |
| Polars | — | 7.077 | — | 0.010 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,285.773 | 332.174 | 1,617.947 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 816.969 | 0.000 | 816.969 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (4M and 6M rows)

![Outer alignment of default ranges (4M and 6M rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.381 | 2.409 | 0.314 | 0.129 |
| Parakeet (native pandas inputs) | 64.605 | 2.710 | 0.093 | 0.003 |
| cuDF (GPU) | 54.876 | — | 0.056 | — |
| pandas (eager) | — | 146.886 | — | 0.148 |
| Polars | — | 18.909 | — | 0.041 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 147.552 | 74.419 | 221.971 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 122.856 | 0.000 | 122.856 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5M rows)

![Static query and column arithmetic (5M rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.362 | 1.740 | 0.298 | 0.146 |
| Parakeet (native pandas input) | 22.480 | 2.689 | 0.025 | 0.003 |
| cuDF (GPU) | 4.106 | — | 0.006 | — |
| pandas (eager) | — | 63.537 | — | 0.095 |
| Polars | — | 3.762 | — | 0.005 |
| DuckDB | — | 12.664 | — | 0.021 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 104.972 | 186.536 | 291.507 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 141.157 | 0.000 | 141.157 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (20M rows)

![Dictionary-encoded indicator columns (20M rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.710 | 0.396 | 0.611 | 0.322 |
| Parakeet (native categorical input) | 17.766 | 0.874 | 0.233 | 0.002 |
| cuDF (GPU) | 8.959 | — | 0.013 | — |
| pandas (eager) | — | 145.653 | — | 0.150 |
| Polars | — | 5.422 | — | 0.006 |
| DuckDB | — | 177.725 | — | 0.194 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 458.693 | 131.187 | 589.879 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 192.500 | 1.105 | 193.605 | 5 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 315.978 | 0.000 | 315.978 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Climate arrays {#23-labeled-climate-arrays}

Align fields by dimension name, then compute temperature changes or spatial
means. Resident arrays omit xarray metadata handling.

[`labeled_arrays.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/labeled_arrays.py)

<!-- measurements labeled_arrays -->

### Weighted temperature differences (192 × 512 × 512)

![Weighted temperature differences (192 × 512 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.012 | 3.912 | 1.502 | 1.079 |
| Parakeet (resident arrays) | 0.615 | 3.745 | 0.124 | 0.150 |
| xarray with CuPy | 1.602 | — | 0.300 | — |
| JAX (jit) | 0.346 | 71.974 | 0.648 | 0.116 |
| PyTorch (eager) | 1.196 | 34.619 | 0.041 | 0.063 |
| PyTorch (torch.compile) | 0.226 | 2.778 | 3.888 | 2.297 |
| xarray with NumPy | — | 199.038 | — | 0.194 |
| Numba (parallel) | — | 15.856 | — | 0.887 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,136.387 | 325.135 | 1,461.522 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 115.104 | 0.786 | 115.891 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 921.822 | 0.000 | 921.822 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 142.338 | 0.000 | 142.338 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (512 × 512 × 384)

![Datetime range and 4 × 3 spatial means (512 × 512 × 384)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.889 | 2.700 | 0.766 | 0.292 |
| Parakeet (resident arrays) | 0.251 | 1.756 | 0.272 | 0.179 |
| xarray with CuPy | 1.951 | — | 0.169 | — |
| JAX (jit) | 0.551 | 53.069 | 0.537 | 0.070 |
| PyTorch (eager) | 1.724 | 54.007 | 0.075 | 0.054 |
| PyTorch (torch.compile) | 0.289 | 20.881 | 1.237 | 0.845 |
| xarray with NumPy | — | 640.857 | — | 0.658 |
| Numba (parallel) | — | 1.591 | — | 0.572 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 409.590 | 345.459 | 755.049 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 109.547 | 157.507 | 267.054 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 284.673 | 0.000 | 284.673 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 173.697 | 0.000 | 173.697 | 0 | 0 |

<!-- end measurements -->

## Posting indexes {#25-typed-posting-indexes}

Build an index of distinct values per key and return query sums to the host.
CUDA timings include transfers. Python sets provide the reference.

[`local_containers.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.364 | 0.971 | 7.011 | 1.443 |
| CuPy | 1.913 | — | 0.923 | — |
| PyTorch (unique + bincount) | 2.353 | 3.642 | 0.143 | 0.009 |
| JAX (jit sort + segment_sum) | 1.666 | 7.935 | 0.140 | 0.172 |
| NumPy | — | 34.853 | — | 0.043 |
| Numba (parallel) | — | 0.301 | — | 2.002 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,934.298 | 505.317 | 2,439.615 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,304.926 | 0.000 | 1,304.926 | 0 | 0 |

<!-- end measurements -->

## Variable-length inputs {#27-irregular-histories-token-counts-and-grouped-products}

Multiply matrices of varying height, sum matching events in each history’s
last 50 ticks or count non-padding tokens. Inputs include empty groups.

[`ragged_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (128 groups, 512 × 256 weights)

![Packed grouped products (128 groups, 512 × 256 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.822 | 5.230 | 1.306 | 1.079 |
| Parakeet (per-group loop) | 19.565 | 5.376 | 1.424 | 0.112 |
| JAX ragged_dot | 10.478 | 255.231 | 8.645 | 0.280 |
| PyTorch (grouped matmul) | 4.257 | 6.701 | 0.031 | 0.018 |
| Numba (parallel) | — | 20.381 | — | 0.718 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,131.038 | 151.079 | 1,282.117 | 0 | 0 |
    | Parakeet (per-group loop) | A100 | 278.721 | 1,112.892 | 1,391.613 | 0 | 0 |
    | Parakeet | 32-core CPU | 928.387 | 0.000 | 928.387 | 0 | 0 |
    | Parakeet (per-group loop) | 32-core CPU | 100.953 | 0.000 | 100.953 | 0 | 0 |

### Windowed event sums (524,288 histories)

![Windowed event sums (524,288 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.544 | 2.682 | 0.943 | 0.744 |
| Parakeet (comprehension) | 0.521 | 2.619 | 0.210 | 0.125 |
| CuPy | 2.563 | — | 0.641 | — |
| PyTorch (eager) | 2.373 | 86.110 | 0.106 | 0.087 |
| PyTorch (torch.compile) | 1.779 | 57.312 | 3.489 | 2.329 |
| JAX (jit) | 1.180 | 56.158 | 0.444 | 0.103 |
| NumPy | — | 166.421 | — | 0.170 |
| Numba (parallel) | — | 2.582 | — | 0.611 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 875.184 | 61.478 | 936.662 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 113.487 | 91.018 | 204.505 | 0 | 0 |
    | Parakeet | 32-core CPU | 735.197 | 0.000 | 735.197 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 118.826 | 0.000 | 118.826 | 0 | 0 |

### Non-padding token counts (524,288 rows)

![Non-padding token counts (524,288 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.229 | 0.503 | 0.155 | 0.092 |
| Parakeet (comprehension) | 0.230 | 0.480 | 0.090 | 0.090 |
| CuPy | 1.622 | — | 0.216 | — |
| PyTorch (eager) | 1.487 | 56.200 | 0.010 | 0.056 |
| PyTorch (torch.compile) | 1.333 | 55.281 | 0.318 | 0.729 |
| JAX (jit) | 1.038 | 51.684 | 0.047 | 0.081 |
| NumPy | — | 72.634 | — | 0.073 |
| Numba (parallel) | — | 1.252 | — | 0.337 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 85.646 | 64.711 | 150.357 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 85.019 | 0.328 | 85.346 | 1 | 0 |
    | Parakeet | 32-core CPU | 88.284 | 0.000 | 88.284 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 86.873 | 0.000 | 86.873 | 0 | 0 |

<!-- end measurements -->

## JSON parsing {#28-data-parallel-json-and-ndjson-parsing}

Locate structural characters, parse log lines into typed columns or extract
nested fields. The checks use NumPy for structural positions and Python’s
`json.loads` for field values.

[`json_parsing.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300k nested objects)

![JSON structural indexing (22.6 MB, 300k nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.551 | 53.697 | 1.743 | 1.135 |
| CuPy (vectorized) | 10.774 | — | 1.181 | — |
| PyTorch (CUDA vectorized) | 114.121 | — | 0.251 | — |
| JAX (jit associative_scan) | 7.970 | 219.279 | 4.854 | 0.489 |
| NumPy (vectorized) | — | 592.062 | — | 0.577 |
| PyTorch (vectorized) | — | 477.277 | — | 0.465 |
| Numba (serial scan) | — | 89.828 | — | 0.520 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,183.235 | 525.838 | 1,709.074 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 939.695 | 0.000 | 939.695 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500k records)

![NDJSON log to typed columns (27.7 MB, 500k records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.685 | 3.938 | 1.182 | 0.832 |
| CuPy RawKernel (parallel line parse) | 0.814 | — | 0.080 | — |
| cuDF (GPU read_json) | 31.150 | — | 0.119 | — |
| Python (json.loads) | — | 1,522.390 | — | 1.515 |
| orjson (loads) | — | 434.298 | — | 0.440 |
| pandas (read_json) | — | 761.389 | — | 0.786 |
| PyArrow (read_json) | — | 24.290 | — | 0.035 |
| Polars (read_ndjson) | — | 18.701 | — | 0.032 |
| Numba (parallel) | — | 17.702 | — | 2.786 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 993.053 | 177.648 | 1,170.701 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 823.392 | 0.000 | 823.392 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300k records)

![Nested JSON array extraction (22.6 MB, 300k records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.272 | 59.312 | 1.002 | 0.461 |
| Python (json.loads + extract) | 887.282 | 622.825 | 0.878 | 0.640 |
| orjson (loads + extract) | 632.015 | 459.342 | 0.631 | 0.461 |
| pandas (json_normalize) | — | 2,331.258 | — | 2.424 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 709.957 | 265.424 | 975.381 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 394.554 | 0.000 | 394.554 | 0 | 0 |

<!-- end measurements -->

## Appendix · Compiler measurements {#compiler-measurements}

### Planning matrix and graph operations {#17-distributive-index-network-planning}

Compare automatic planning, unplanned execution and hand-factored JAX.
The graph tasks test reachability and minimum bottleneck cost over two edges.
The projected moments compare direct PTX with NVRTC.

[`index_networks.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/index_networks.py)

<!-- measurements index_networks -->

#### Four matrix factors and one vector (width 4,096)

![Four matrix factors and one vector (width 4,096)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.333 | 1.930 | 2.302 | 1.656 |
| Parakeet (source order) | 0.337 | 1.944 | 0.181 | 0.074 |
| JAX jit (factored) | 0.370 | 5.430 | 0.616 | 0.050 |
| PyTorch (factored) | 0.259 | 1.581 | 0.001 | 0.020 |
| PyTorch (torch.compile) | 0.244 | 1.631 | 2.717 | 2.129 |
| Numba (factored) | — | 1.634 | — | 0.573 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,958.438 | 313.870 | 2,272.308 | 0 | 0 |
    | Parakeet (source order) | A100 | 171.612 | 0.938 | 172.550 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,505.682 | 0.000 | 1,505.682 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 68.878 | 0.000 | 68.878 | 0 | 0 |

#### Boolean reachability (2,048 × 1,024 × 1,536)

![Boolean reachability (2,048 × 1,024 × 1,536)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.115 | 0.275 | 0.477 | 0.175 |
| Parakeet (source order) | 16.369 | 0.157 | 0.389 | 0.104 |
| JAX jit (factored) | 0.118 | 0.541 | 0.151 | 0.039 |
| PyTorch (factored) | 0.070 | 0.111 | 0.023 | 0.025 |
| PyTorch (torch.compile) | 0.070 | 0.301 | 0.590 | 0.840 |
| Numba (parallel) | — | 0.067 | — | 0.606 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 129.722 | 340.322 | 470.044 | 0 | 0 |
    | Parakeet (source order) | A100 | 104.721 | 262.564 | 367.285 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 172.204 | 0.000 | 172.204 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 100.843 | 0.000 | 100.843 | 0 | 0 |

#### Minimum bottleneck cost (2,048 × 1,024 × 1,536)

![Minimum bottleneck cost (2,048 × 1,024 × 1,536)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.123 | 0.112 | 0.506 | 0.119 |
| Parakeet (source order) | 18.614 | 23.555 | 0.439 | 0.131 |
| JAX jit (factored) | 0.106 | 1.155 | 0.169 | 0.042 |
| PyTorch (factored) | 0.066 | 0.104 | 0.029 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.046 | 0.403 | 0.690 |
| Numba (parallel) | — | 0.030 | — | 0.794 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 135.627 | 363.408 | 499.035 | 0 | 0 |
    | Parakeet (source order) | A100 | 107.344 | 307.646 | 414.990 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 115.709 | 0.000 | 115.709 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 103.183 | 0.000 | 103.183 | 0 | 0 |

#### Shared input projections (32,768 rows, widths 512 / 385 / 256)

![Shared input projections (32,768 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 2.304 | 14.062 | 0.318 | 0.094 |
| Parakeet (separate projections) | 2.309 | 14.469 | 0.176 | 0.089 |
| JAX jit (factored) | 2.676 | 41.987 | 6.586 | 0.102 |
| PyTorch (factored) | 2.273 | 22.331 | 0.005 | 0.014 |
| PyTorch (torch.compile) | 2.317 | 21.857 | 0.696 | 0.733 |
| Numba (factored) | — | 25.244 | — | 0.458 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 141.680 | 3.811 | 145.491 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 151.058 | 9.990 | 161.048 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 74.347 | 0.000 | 74.347 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 69.441 | 0.000 | 69.441 | 0 | 0 |

#### Two projected moments (256 × 512 × 512)

![Two projected moments (256 × 512 × 512)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.642 | 5.012 | 0.156 | 0.135 |
| Parakeet (NVRTC) | 0.661 | Not run on this backend | 0.188 | — |
| JAX jit | 0.587 | 5.871 | 0.472 | 0.020 |
| PyTorch (eager) | 1.491 | 41.740 | 0.015 | 0.042 |
| PyTorch (torch.compile) | 0.426 | 7.934 | 0.637 | 0.760 |
| Numba (parallel) | — | 58.904 | — | 0.663 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 94.481 | 56.368 | 150.849 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 93.004 | 89.924 | 182.928 | 0 | 0 |
    | Parakeet | 32-core CPU | 127.210 | 0.000 | 127.210 | 0 | 0 |

<!-- end measurements -->

### Dictionary labels {#20-dictionary-label-comparisons}

Host columns include conversion and transfer. Resident inputs already
contain integer codes, validity masks and labels. Both paths check all 64M results.

[`dictionary_columns.py`](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/dictionary_columns.py)

<!-- measurements dictionary_columns -->

#### Dictionary equality from native host columns (64M rows)

![Dictionary equality from native host columns (64M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 26.977 | 0.808 | 1.432 | 1.044 |
| Parakeet (Arrow input) | 101.095 | 50.621 | 0.489 | 0.247 |
| cuDF (GPU Categorical) | 6.826 | — | 0.040 | — |
| pandas Categorical | — | 13.527 | — | 0.015 |
| PyArrow (compute) | — | 1,233.082 | — | 1.189 |
| Polars (Categorical) | — | 25.579 | — | 0.035 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,203.461 | 121.464 | 1,324.924 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 216.362 | 127.033 | 343.395 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 848.084 | 0.000 | 848.084 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 195.335 | 0.000 | 195.335 | 0 | 0 |

#### Dictionary equality from resident integer codes (64M rows)

![Dictionary equality from resident integer codes (64M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.311 | 0.664 | 0.211 | 0.084 |
| JAX jit (static dictionary) | 0.318 | 8.547 | 0.082 | 0.049 |
| PyTorch (static dictionary) | 0.266 | 11.634 | 0.037 | 0.011 |
| PyTorch (torch.compile) | 0.186 | 24.622 | 2.999 | 2.126 |
| Numba (parallel) | — | 5.612 | — | 0.499 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 140.012 | 67.361 | 207.373 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 80.313 | 0.000 | 80.313 | 0 | 0 |

<!-- end measurements -->

### Scaling nearest-neighbor search {#scaling-exact-1-nn-with-reference-count}

The A100 runs the same queries with and without tiling. Both paths check
the exact indices with BLAS and tensor cores disabled.

<!-- measurements pairwise -->

#### Exact 1-NN · 1,024 reference points

1,024 queries × 32 features

![Exact 1-NN · 1,024 reference points](assets/release/pairwise-1024.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 7.516 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.685 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.667 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.753 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.321 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.733 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.430 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.778 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.099 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.114 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.644 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.023 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

### First calls and shape reuse {#cold-compile-times-first-call-vs-warmed-runtime}

Successive shapes run in one CPU process. A first call at a new shape
includes compilation only if it needs a new specialization.
[Measure compilation](api.md#parakeet.measure_compilation)

<!-- measurements shape_reuse -->

#### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.160 | 1.121 |
| Parakeet (comprehension) | 0.069 | 0.265 |
| Parakeet (parallel primitives) | 0.066 | 0.267 |
| Parakeet (mapped kernel) | 0.062 | 0.260 |
| Parakeet (for loop) | 0.062 | 0.267 |
| Numba (parallel) | 0.084 | 0.731 |
| Faiss (IndexFlatL2) | 0.052 | 0.001 |
| SciPy (cKDTree) | 2.339 | 0.003 |
| scikit-learn (brute) | 3.220 | 0.011 |
| PyKeOps | 0.083 | 5.323 |
| NumPy | 7.209 | 0.009 |
| PyTorch (cdist) | 66.857 | 0.056 |
| torch.compile | 14.764 | 3.039 |
| PyTorch (blocked GEMM) | 63.228 | 0.043 |
| torch.compile (blocked GEMM) | 14.996 | 0.134 |
| JAX jit (blocked GEMM) | 0.278 | 0.075 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 983.949 | 0.000 | 983.949 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 262.126 | 0.000 | 262.126 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 265.119 | 0.000 | 265.119 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 257.236 | 0.000 | 257.236 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 264.453 | 0.000 | 264.453 | 0 | 0 |

#### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.322 | 1.178 |
| Parakeet (nn helpers) | 0.318 | 0.094 |
| Parakeet (comprehension) | 0.100 | 0.345 |
| Parakeet (parallel primitives) | 0.317 | 0.090 |
| Parakeet (for loop) | 0.446 | 0.179 |
| Numba (parallel) | 5.991 | 1.140 |
| PyKeOps | 5.997 | 5.349 |
| SciPy (cdist) | 1.291 | 0.004 |
| NumPy | 7.686 | 0.008 |
| PyTorch (cdist) | 78.015 | 0.087 |
| torch.compile | 0.122 | 0.964 |
| PyTorch (blocked GEMM) | 75.678 | 0.053 |
| torch.compile (blocked GEMM) | 20.995 | 0.149 |
| JAX jit (blocked GEMM) | 0.747 | 0.053 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,174.242 | 0.000 | 1,174.242 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 90.805 | 0.000 | 90.805 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 341.661 | 0.000 | 341.661 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 86.226 | 0.000 | 86.226 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 176.310 | 0.000 | 176.310 | 0 | 0 |

#### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.773 | 0.265 |
| Parakeet (comprehension) | 0.844 | 0.002 |
| Parakeet (parallel primitives) | 0.763 | 0.002 |
| Parakeet (mapped kernel) | 0.782 | 0.001 |
| Parakeet (for loop) | 0.787 | 0.001 |
| Numba (parallel) | 3.458 | 0.008 |
| Faiss (IndexFlatL2) | 0.622 | 0.010 |
| SciPy (cKDTree) | 9.932 | 0.011 |
| scikit-learn (brute) | 114.490 | 0.120 |
| PyKeOps | 2.351 | 5.331 |
| NumPy | 303.917 | 0.308 |
| PyTorch (cdist) | 81.556 | 0.062 |
| torch.compile | 38.999 | 0.885 |
| PyTorch (blocked GEMM) | 323.644 | 0.338 |
| torch.compile (blocked GEMM) | 119.993 | 0.956 |
| JAX jit (blocked GEMM) | 3.378 | 0.060 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 260.884 | 0.000 | 260.884 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

#### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.607 | 0.003 |
| Parakeet (nn helpers) | 1.552 | 0.003 |
| Parakeet (comprehension) | 1.836 | 0.003 |
| Parakeet (parallel primitives) | 1.563 | 0.002 |
| Parakeet (for loop) | 3.281 | 0.004 |
| Numba (parallel) | 11.778 | 0.011 |
| PyKeOps | 4.692 | 5.421 |
| SciPy (cdist) | 74.562 | 0.074 |
| NumPy | 325.776 | 0.333 |
| PyTorch (cdist) | 103.764 | 0.179 |
| torch.compile | 3.916 | 1.010 |
| PyTorch (blocked GEMM) | 333.359 | 0.355 |
| torch.compile (blocked GEMM) | 1.349 | 1.008 |
| JAX jit (blocked GEMM) | 4.035 | 0.064 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

#### Causal self-attention

3 inputs · 1 × 4 × 512 × 64 each

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.396 | 0.303 |
| Parakeet (nn helpers) | 0.405 | 0.104 |
| Parakeet (parallel primitives) | 0.403 | 0.644 |
| Numba (parallel) | 2.016 | 0.930 |
| NumPy | 5.679 | 0.023 |
| PyTorch SDPA | 144.228 | 0.257 |
| torch.compile | 151.465 | 0.265 |
| JAX jit (causal SDPA) | 1.047 | 0.071 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 295.018 | 0.000 | 295.018 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 100.279 | 0.000 | 100.279 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 640.080 | 0.000 | 640.080 | 0 | 0 |

#### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.734 | 0.233 |
| Parakeet (nn helpers) | 0.729 | 0.082 |
| Parakeet (parallel primitives) | 0.746 | 0.229 |
| Numba (parallel) | 23.998 | 0.580 |
| NumPy | 2.411 | 0.014 |
| PyTorch (cross_entropy) | 12.000 | 0.034 |
| torch.compile | 20.997 | 1.034 |
| JAX jit (blocked logsumexp) | 2.155 | 0.075 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 229.229 | 0.000 | 229.229 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 77.575 | 0.000 | 77.575 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 225.580 | 0.000 | 225.580 | 0 | 0 |

#### GBDT histogram split

3 inputs · 262,144 each

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.124 | 0.177 |
| Parakeet (comprehension) | 0.116 | 0.169 |
| Parakeet (array expressions) | 0.061 | 0.173 |
| Parakeet (for loop) | 0.058 | 0.173 |
| Numba (parallel) | 17.998 | 1.301 |
| Numba (serial) | 0.280 | 0.296 |
| NumPy | 0.734 | 0.001 |
| PyTorch (scatter_add) | 0.630 | 0.001 |
| torch.compile | 0.625 | 0.874 |
| JAX jit (segment sum) | 0.430 | 0.055 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 173.508 | 0.000 | 173.508 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 165.980 | 0.000 | 165.980 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 169.591 | 0.000 | 169.591 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 169.640 | 0.000 | 169.640 | 0 | 0 |

<!-- end measurements -->

## Hardware and methodology {#hardware-methodology-and-raw-data}

Both Google Cloud runs use matched inputs. The CPU uses one thread per
physical core. CUDA calls synchronize before timing ends. The suite normally
times five calls and caps repeats for calls over two seconds. It skips some
very slow comparators. A second pass uses `PARAKEET_BLAS=0`.

[Comparison setup](https://github.com/iskandr/parakeet/blob/v2.6.0/benchmarks/README.md#reproducing-the-a100-comparisons) · [Release source](https://github.com/iskandr/parakeet/tree/v2.6.0/benchmarks) · [Earlier results](benchmarks-archive.md)

<!-- hardware records -->

Measured commit [`6892e7500983`](https://github.com/iskandr/parakeet/commit/6892e7500983b8f4b33e8eefd30c8c582a5ed2aa).

| Tier | Hardware allocation | Python | NumPy | PyTorch | JAX |
|---|---|---|---|---|---|
| A100 | NVIDIA A100-SXM4-40GB · GCP `a2-highgpu-1g` in `us-central1-a` | 3.12.3 | 2.4.6 | 2.16.0+cu132 | 0.12.2 |
| 32-core CPU | 32 physical cores · GCP `n2-standard-64` in `us-east1-b` | 3.12.3 | 2.5.5 | 2.16.0+cu132 | 0.12.2 |

### Failures and coverage

No unexpected failures. Expected baseline memory limits appear in the tables.

All shared Parakeet implementations ran on both devices.

<!-- end hardware records -->

### Reproduce the results

```bash
python -m benchmarks --device cuda --benchmarks all --scale suite --clean-cache --out-dir results/a100
python -m benchmarks --device cpu --threads 32 --benchmarks all --scale suite --clean-cache --out-dir results/cpu32
python -m benchmarks.gpu_pairwise_fold --output results/a100/pairwise.json
python -m benchmarks.release_comparison cpu results/cpu32/shape_reuse.json --scale release --all-tasks --threads 32 --repeats 11
```

Regenerate these charts and tables with `python -m tools.render_release_benchmarks`.

### GPU generations {#multi-gpu-architecture-scaling-a100-h100-h200-b200}

This separate [v2.1.0 comparison](https://github.com/iskandr/parakeet/releases/tag/v2.1.0)
used the same Python source on four GPUs. The H100, H200 and B200 runs used
Modal with CUDA 12.9. Faiss and PyTorch’s distance comparison failed in that
environment. The release archive includes the raw samples.

#### nanoGPT training

TF32 medians are in milliseconds. Parentheses show first-call seconds.

| Config &amp; GPU | Parakeet | Parakeet (`BLAS=0`) | Parakeet module | `torch.compile` | `torch.compile` SDPA | JAX `jit` |
|---|---:|---:|---:|---:|---:|---:|
| `small` · A100 (`sm_80`) | 2.50 (`4.74s`) | 2.25 (`4.38s`) | 2.89 (`4.90s`) | 4.37 (`6.19s`) | 4.62 (`10.63s`) | 1.88 (`18.44s`) |
| `small` · H100 (`sm_90a`) | 1.42 (`2.93s`) | 1.21 (`4.26s`) | 1.64 (`2.90s`) | 2.38 (`3.51s`) | 2.41 (`5.06s`) | 1.32 (`2.87s`) |
| `small` · H200 (`sm_90a`) | 1.93 (`3.56s`) | 1.57 (`5.07s`) | 2.15 (`3.58s`) | 3.29 (`4.44s`) | 3.23 (`6.38s`) | 2.19 (`3.54s`) |
| `small` · B200 (`sm_100a`) | 0.88 (`3.12s`) | 0.93 (`4.43s`) | 1.07 (`2.11s`) | 1.44 (`2.83s`) | 1.51 (`3.55s`) | 1.46 (`3.43s`) |
| `med` · A100 (`sm_80`) | 5.47 (`6.12s`) | 7.19 (`5.22s`) | 5.86 (`4.12s`) | 7.08 (`10.11s`) | 7.62 (`10.65s`) | 5.74 (`27.28s`) |
| `med` · H100 (`sm_90a`) | 2.77 (`3.75s`) | 3.54 (`3.85s`) | 3.10 (`2.86s`) | 3.81 (`5.38s`) | 3.83 (`5.69s`) | 3.48 (`4.55s`) |
| `med` · H200 (`sm_90a`) | 3.96 (`4.47s`) | 4.22 (`4.62s`) | 4.13 (`3.53s`) | 5.57 (`7.40s`) | 5.57 (`7.32s`) | 4.38 (`6.19s`) |
| `med` · B200 (`sm_100a`) | 2.13 (`2.95s`) | 2.71 (`2.67s`) | 2.28 (`2.19s`) | 2.38 (`3.97s`) | 3.11 (`4.73s`) | 4.18 (`6.26s`) |
| `large` · A100 (`sm_80`) | 17.47 (`5.50s`) | 25.69 (`5.04s`) | 19.43 (`5.47s`) | 16.29 (`17.18s`) | 17.36 (`12.67s`) | 20.75 (`30.81s`) |
| `large` · H100 (`sm_90a`) | 8.92 (`3.66s`) | 14.33 (`3.62s`) | 9.10 (`3.64s`) | 7.99 (`7.62s`) | 7.93 (`7.51s`) | 9.64 (`5.43s`) |
| `large` · H200 (`sm_90a`) | 8.80 (`4.16s`) | 14.29 (`4.26s`) | 8.96 (`4.14s`) | 7.86 (`9.99s`) | 7.93 (`9.43s`) | 8.47 (`6.58s`) |
| `large` · B200 (`sm_100a`) | 6.30 (`2.75s`) | 9.45 (`2.65s`) | 6.70 (`2.85s`) | 4.42 (`7.14s`) | 4.98 (`4.73s`) | 7.49 (`6.30s`) |

#### Warm medians by device (ms)

| Workload | 32-core CPU | A100 (`sm_80`) | H100 (`sm_90a`) | H200 (`sm_90a`) | B200 (`sm_100a`) | B200 vs A100 |
|---|---:|---:|---:|---:|---:|---:|
| Exact 1-NN (`12k × 49k × 32`) | 111.70 | 9.59 | 4.63 | 4.49 | 3.35 | 2.87× |
| Gaussian RBF (`12k × 49k × 32`) | 49.11 | 12.36 | 6.12 | 6.16 | 7.12 | 1.73× |
| Causal Attention (`B8 H8 T1024 D64`) | 71.22 | 4.11 | 3.67 | 3.68 | 2.73 | 1.51× |
| Linear Cross-Entropy (`4096 × 256 × 8192`) | 138.76 | 13.65 | 6.93 | 7.10 | 7.28 | 1.87× |
| 2D Bilateral Filter (`3072², 13×13`) | 68.38 | 4.51 | 2.27 | 2.32 | 1.98 | 2.28× |
| Sinkhorn OT (`2048², 60 iters`) | 17.21 | 3.45 | 1.37 | 1.44 | 2.30 | 1.50× |
| Lorenz-63 RK4 (`1M × 500`) | 62.06 | 6.66 | 1.60 | 1.64 | 1.38 | 4.84× |
| L2 Logistic Regression (`100k × 128`, fused) | 39.71 | 7.85 | 5.75 | 5.69 | 5.88 | 1.34× |
| Ragged Grouped Products (`64 groups`) | 1.53 | 0.26 | 0.16 | 0.17 | 0.16 | 1.62× |
| JSON Structural Index (`~23 MB`) | 62.08 | 5.56 | 3.21 | 3.09 | 3.80 | 1.46× |
| NDJSON Columns (`~28 MB`) | 2.93 | 0.69 | 0.32 | 0.34 | 0.25 | 2.71× |
| Nested JSON Extract (`~23 MB`) | 64.85 | 7.29 | 4.74 | 5.48 | 4.77 | 1.53× |
| Isovar Assembly (`2k loci, 100k reads`) | 1.34 | 30.13 | 15.85 | 16.64 | 14.52 | 2.07× |
