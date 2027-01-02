# Full benchmark results

Parakeet v2.7.0 was measured on an NVIDIA A100 and a 32-core CPU.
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

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/algebraic_gallery.py#L44) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.267 | 108.840 | 1.675 | 1.399 |
| Parakeet (comprehension) | 9.928 | 120.718 | 0.167 | 0.393 |
| Parakeet (parallel primitives) | 9.968 | 109.098 | 0.593 | 0.384 |
| Parakeet (mapped kernel) | 9.933 | 111.220 | 0.152 | 0.373 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.418 | 433.907 | 0.192 | 0.399 |
| torch.compile | 4.892 | 219.347 | 9.094 | 15.084 |
| PyTorch (blocked GEMM) | 14.537 | 4,708.738 | 0.015 | 4.868 |
| torch.compile (broadcast) | 18.610 | — | 4.506 | — |
| JAX jit | 32.857 | — | 4.908 | — |
| JAX jit (blocked GEMM) | 8.706 | 167.530 | 2.201 | 0.335 |
| Faiss (IndexFlatL2) | 4.768 | 87.898 | 0.078 | 0.162 |
| PyKeOps | 16.846 | 329.697 | 0.150 | 7.542 |
| Numba (parallel) | — | 490.133 | — | 1.857 |
| SciPy (cKDTree) | — | 879.667 | — | 0.827 |
| scikit-learn (brute) | — | 1,826.991 | — | 1.816 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 395.445 | — | 1.484 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,153.448 | 483.465 | 1,636.913 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 146.845 | 1.807 | 148.652 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.092 | 447.992 | 577.085 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 133.048 | 1.794 | 134.842 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,119.592 | 0.000 | 1,119.592 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 277.721 | 0.000 | 277.721 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 270.507 | 0.000 | 270.507 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 258.901 | 0.000 | 258.901 | 0 | 0 |

<!-- end measurements -->

## Gaussian kernel regression {#gaussian-rbf-kernel-regression}

Average the training targets using distance-based weights. The CUDA
comprehension computes and normalizes the weights in one kernel.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/algebraic_gallery.py#L201) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.383 | 48.350 | 0.901 | 1.351 |
| Parakeet (nn helpers) | 11.572 | 48.462 | 0.157 | 0.145 |
| Parakeet (comprehension) | 11.644 | 108.509 | 0.858 | 0.456 |
| Parakeet (parallel primitives) | 11.622 | 48.640 | 0.151 | 0.140 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.481 | 433.740 | 0.033 | 0.491 |
| torch.compile | 3.836 | 178.496 | 4.752 | 1.268 |
| PyTorch (blocked GEMM) | 13.116 | 3,237.478 | 0.024 | 3.161 |
| torch.compile (broadcast) | 9.873 | — | 5.320 | — |
| JAX jit | 20.757 | — | 1.827 | — |
| JAX jit (blocked GEMM) | 6.187 | 257.475 | 2.590 | 0.362 |
| PyKeOps | 11.301 | 283.893 | 0.117 | 5.744 |
| Numba (parallel) | — | 321.817 | — | 1.480 |
| SciPy (cdist) | — | 4,979.404 | — | 5.141 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 334.269 | — | 1.447 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 130.070 | 752.009 | 882.079 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 137.039 | 1.422 | 138.462 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 130.442 | 709.725 | 840.167 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 130.840 | 1.432 | 132.272 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,279.923 | 0.000 | 1,279.923 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 93.487 | 0.000 | 93.487 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 344.793 | 0.000 | 344.793 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 88.602 | 0.000 | 88.602 | 0 | 0 |

<!-- end measurements -->

## Causal self-attention {#causal-self-attention}

Each token attends only to itself and earlier tokens. Both Parakeet
implementations use online softmax on CUDA.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/algebraic_gallery.py#L483) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

3 inputs · 8 × 16 × 2,048 × 64 each

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 4.117 | 62.353 | 2.319 | 0.404 |
| Parakeet (nn helpers) | 4.064 | 61.903 | 0.184 | 0.181 |
| Parakeet (parallel primitives) | 3.245 | 62.280 | 2.368 | 0.431 |
| CuPy | 35.644 | — | 1.129 | — |
| PyTorch SDPA | 3.396 | 8,094.057 | 0.013 | 9.066 |
| torch.compile | 3.504 | 7,575.395 | 0.140 | 7.649 |
| JAX jit | 6.613 | — | 2.618 | — |
| JAX jit (causal SDPA) | 6.627 | 594.001 | 0.668 | 0.497 |
| Numba (parallel) | — | 551.803 | — | 1.993 |
| NumPy | — | 3,773.914 | — | 4.295 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 163.080 | 2,142.928 | 2,306.008 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 167.415 | 3.896 | 171.311 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 248.662 | 2,107.326 | 2,355.987 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 320.563 | 0.000 | 320.563 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 114.657 | 0.000 | 114.657 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 364.305 | 0.000 | 364.305 | 0 | 0 |

<!-- end measurements -->

## Tree splits and training {#gbdt-histogram-split-and-decision-tree-training}

The split test bins gradients and Hessians and selects the best threshold.
The tree tests compare balanced and skewed data. Parakeet starts with host
arrays and returns the tree to the host. XGBoost starts with a prepared matrix.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/algebraic_gallery.py#L293) · [`cudatree_gbdt.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/cudatree_gbdt.py#L311) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/release_comparison.py#L611) · [`tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

3 inputs · 16M each

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.815 | 2.173 | 0.528 | 0.193 |
| Parakeet (comprehension) | 0.794 | 2.021 | 0.394 | 0.180 |
| Parakeet (array expressions) | 0.827 | 2.076 | 0.183 | 0.183 |
| Parakeet (for loop) | 0.822 | 2.447 | 0.288 | 0.184 |
| CuPy | 6.731 | — | 1.124 | — |
| PyTorch (scatter_add) | 10.632 | 44.847 | 0.068 | 0.046 |
| torch.compile | 5.394 | 37.424 | 0.819 | 0.948 |
| JAX jit | 6.891 | — | 0.497 | — |
| JAX jit (segment sum) | 8.644 | 44.271 | 0.491 | 0.097 |
| Numba (parallel) | — | 20.982 | — | 1.409 |
| Numba (serial) | — | 24.028 | — | 0.332 |
| NumPy | — | 76.581 | — | 0.075 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 185.250 | 333.233 | 518.483 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 168.063 | 217.667 | 385.729 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 172.763 | 1.607 | 174.370 | 4 | 0 |
    | Parakeet (for loop) | A100 | 169.382 | 109.374 | 278.756 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 185.728 | 0.000 | 185.728 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 173.477 | 0.000 | 173.477 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 176.445 | 0.000 | 176.445 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 176.988 | 0.000 | 176.988 | 0 | 0 |

### Single-tree training on balanced data

250k rows × 32 features, depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 627.663 | 39.300 | 3.639 | 1.635 |
| Parakeet (BFS->DFS) | 630.296 | 38.428 | 2.809 | 0.947 |
| XGBoost (CUDA hist, 1 tree) | 8.502 | — | 0.055 | — |
| CatBoost (CUDA, 1 tree) | 1,216.333 | — | 0.356 | — |
| CatBoost (CPU, 1 tree) | — | 140.616 | — | 0.200 |
| scikit-learn (HistGB) | — | 382.023 | — | 0.470 |
| LightGBM (1 tree) | — | 8.031 | — | 0.707 |
| XGBoost (hist, 1 tree) | — | 3.361 | — | 0.374 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,113.173 | 215.687 | 2,328.860 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,394.614 | 354.037 | 1,748.651 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,445.458 | 0.000 | 1,445.458 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 900.860 | 0.000 | 900.860 | 0 | 0 |

### Single-tree training on skewed data

250k rows × 32 features, depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 355.202 | 19.278 | 0.415 | 0.028 |
| Parakeet (BFS->DFS) | 352.283 | 20.717 | 0.373 | 0.023 |
| XGBoost (CUDA hist, 1 tree) | 7.221 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,212.130 | — | 0.288 | — |
| CatBoost (CPU, 1 tree) | — | 137.899 | — | 0.153 |
| scikit-learn (HistGB) | — | 363.974 | — | 0.383 |
| LightGBM (1 tree) | — | 18.601 | — | 0.134 |
| XGBoost (hist, 1 tree) | — | 2.496 | — | 0.036 |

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

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/algebraic_gallery.py#L617) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.077 | 132.646 | 2.642 | 0.352 |
| Parakeet (nn helpers) | 15.972 | 132.930 | 0.140 | 0.220 |
| Parakeet (parallel primitives) | 13.036 | 131.312 | 0.634 | 0.370 |
| CuPy | 19.980 | — | 0.935 | — |
| PyTorch (cross_entropy) | 6.019 | 217.191 | 0.008 | 0.366 |
| torch.compile | 3.963 | 145.206 | 2.086 | 1.288 |
| JAX jit | 4.372 | — | 2.311 | — |
| JAX jit (blocked logsumexp) | 7.656 | 130.419 | 1.638 | 0.207 |
| Numba (parallel) | — | 707.822 | — | 1.149 |
| NumPy | — | 869.752 | — | 0.913 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,152.814 | 466.622 | 2,619.437 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 116.685 | 1.339 | 118.024 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 147.987 | 466.073 | 614.061 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 206.286 | 0.000 | 206.286 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 81.976 | 0.000 | 81.976 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 234.267 | 0.000 | 234.267 | 0 | 0 |

<!-- end measurements -->

## nanoGPT training {#end-to-end-nanogpt-training-nvidia-a100}

One step includes the forward pass, backpropagation and an Adam update.
The first gradients and updates are checked against eager PyTorch FP32.
Launch counts include generated and vendor kernels.

[`nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/nanogpt.py#L47) · [Parakeet training](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/nanogpt_bench.py#L352) · [PyTorch and JAX](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT · 2 layers (batch 16, 64 tokens, width 128)

![nanoGPT · 2 layers (batch 16, 64 tokens, width 128)](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 10.356 | 13.199 | 0.532 | 0.687 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.527 | 21.601 | 8.751 | 3.444 | 7.2e-08 | 9.2e-08 | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 3.023 | 9.191 | 6.155 | 2.273 | 5.8e-08 | 7.6e-08 | 172 |
| Parakeet NumPy functional TF32 | 2.911 | Not run on this backend | 5.675 | — | 7.6e-05 | — | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 3.065 | Not run on this backend | 6.419 | — | 7.7e-05 | — | 172 |
| torch.compile FP32 | 4.335 | 8.686 | 17.186 | 21.021 | 9.2e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.348 | — | 6.223 | — | 6.9e-05 | — | — |
| torch.compile SDPA TF32 | 4.488 | — | 10.666 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.428 | 15.225 | 59.981 | 0.551 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.972 | — | 18.623 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,498.460 | 2,861.710 | 8,360.170 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 3,333.373 | 2,620.695 | 5,954.068 | 16 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,806.918 | 2,639.802 | 5,446.720 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,634.333 | 2,579.559 | 6,213.891 | 20 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,381.904 | 0.000 | 3,381.904 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,210.258 | 0.000 | 2,210.258 | 0 | 0 |

### nanoGPT · 4 layers (batch 32, 128 tokens, width 256)

![nanoGPT · 4 layers (batch 32, 128 tokens, width 256)](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.893 | 75.236 | 0.035 | 0.107 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 12.769 | 76.844 | 5.083 | 2.900 | 1.5e-07 | 1.7e-07 | 285 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 12.531 | 69.376 | 4.907 | 2.922 | 1.6e-07 | 2e-07 | 308 |
| Parakeet NumPy functional TF32 | 6.586 | Not run on this backend | 4.872 | — | 7.8e-05 | — | 293 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 6.307 | Not run on this backend | 4.540 | — | 7.8e-05 | — | 316 |
| torch.compile FP32 | 8.530 | 53.513 | 13.060 | 8.208 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.255 | — | 10.144 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.661 | — | 10.740 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.756 | 123.244 | 87.703 | 0.844 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.761 | — | 27.338 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,450.696 | 252.382 | 4,703.078 | 36 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 4,407.217 | 154.726 | 4,561.943 | 42 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,640.846 | 876.594 | 4,517.440 | 37 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,594.123 | 608.738 | 4,202.861 | 46 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,763.884 | 0.000 | 2,763.884 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,784.820 | 0.000 | 2,784.820 | 0 | 0 |

### nanoGPT · 6 layers (batch 32, 256 tokens, width 384)

![nanoGPT · 6 layers (batch 32, 256 tokens, width 384)](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.160 | 450.144 | 0.070 | 0.680 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.478 | 407.407 | 6.192 | 3.736 | 1.8e-07 | 1.5e-07 | 395 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 47.964 | 351.254 | 6.121 | 3.713 | 1.9e-07 | 1.4e-07 | 430 |
| Parakeet NumPy functional TF32 | 18.947 | Not run on this backend | 6.041 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 18.875 | Not run on this backend | 4.956 | — | 8.2e-05 (6 outlier leaves) | — | 448 |
| torch.compile FP32 | 45.922 | 272.561 | 17.710 | 10.512 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.887 | — | 15.824 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.159 | — | 12.342 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 44.741 | 515.575 | 80.982 | 1.438 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 18.979 | — | 28.882 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,466.611 | 64.668 | 5,531.279 | 39 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 5,517.732 | 66.566 | 5,584.298 | 43 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,462.311 | 1,045.458 | 5,507.769 | 41 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,612.510 | 872.846 | 4,485.357 | 48 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,238.914 | 0.000 | 3,238.914 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 3,250.886 | 0.000 | 3,250.886 | 0 | 0 |

<!-- end measurements -->

### CUDA compilers {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

Release runs use NVRTC. To compare NVRTC, NVCC and direct PTX, run
`python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

[`kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/parakeet/backends/kernel_emit_ptx.py) · [`cuda.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/parakeet/backends/cuda.py#L1128) · [`nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/nanogpt_bench.py#L848)

## PyTorch across compilers {#22-one-pytorch-function-across-compilers}

Run the same PyTorch functions through each compiler. The nanoGPT case
checks loss and gradients against eager PyTorch. The [training benchmark](#end-to-end-nanogpt-training-nvidia-a100)
also times the optimizer update.

[`torch_interop.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/torch_interop.py)

<!-- measurements torch_interop -->

### float16 dense product (1,280 × 1,280 × 1,280)

![float16 dense product (1,280 × 1,280 × 1,280)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.324 | 3.423 | 0.288 | 0.141 |
| PyTorch matmul | 0.049 | 2,145.894 | 0.156 | 2.119 |
| torch.compile | 0.106 | 2,143.732 | 0.130 | 2.250 |
| JAX (jit) | 0.217 | 2.685 | 1.241 | 0.033 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 87.722 | 0.114 | 87.835 | 0 | 0 |
    | Parakeet | 32-core CPU | 132.761 | 0.000 | 132.761 | 0 | 0 |

### float16 batched product (64 × 128 × 256 × 128)

![float16 batched product (64 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.333 | 0.670 | 0.103 | 0.114 |
| PyTorch matmul | 0.096 | 223.995 | 0.000 | 0.222 |
| torch.compile | 0.108 | 221.534 | 0.162 | 0.346 |
| JAX (jit) | 0.159 | 1.462 | 1.167 | 0.030 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 92.831 | 0.110 | 92.941 | 0 | 0 |
    | Parakeet | 32-core CPU | 109.004 | 0.000 | 109.004 | 0 | 0 |

### bfloat16 dense product (2,048 × 2,048 × 2,048)

![bfloat16 dense product (2,048 × 2,048 × 2,048)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.339 | 8.069 | 0.175 | 0.117 |
| PyTorch matmul | 0.167 | 19.498 | 0.130 | 0.037 |
| torch.compile | 0.216 | 19.914 | 0.122 | 0.096 |
| JAX (jit) | 0.252 | 6.314 | 1.295 | 0.029 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.533 | 0.104 | 21.637 | 0 | 0 |
    | Parakeet | 32-core CPU | 104.811 | 0.000 | 104.811 | 0 | 0 |

### bfloat16 batched product (64 × 256 × 256 × 256)

![bfloat16 batched product (64 × 256 × 256 × 256)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.346 | 1.532 | 0.036 | 0.114 |
| PyTorch matmul | 0.095 | 2.118 | 0.000 | 0.004 |
| torch.compile | 0.110 | 2.212 | 0.145 | 0.107 |
| JAX (jit) | 0.150 | 1.670 | 1.224 | 0.024 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 26.529 | 0.102 | 26.631 | 0 | 0 |
    | Parakeet | 32-core CPU | 110.165 | 0.000 | 110.165 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.671 | 3.113 | 0.003 | 0.273 |
| PyTorch eager | 0.496 | 5.959 | 0.001 | 0.003 |
| torch.compile | 0.550 | 1.460 | 1.372 | 1.716 |
| JAX (jit value_and_grad) | 0.238 | 3.082 | 0.206 | 0.072 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (compiled VJP) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (compiled VJP) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.422 | 13.956 | 7.722 | 3.431 |
| PyTorch eager | 6.972 | 10.527 | 0.007 | 0.011 |
| torch.compile | 2.885 | 4.567 | 5.395 | 4.844 |
| JAX (jit value_and_grad) | 1.233 | 20.609 | 60.221 | 0.677 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 882.102 | 882.102 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)

![PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 2.214 | 11.856 | 2.563 | 1.428 |
| PyTorch eager | 1.387 | 10.950 | 0.089 | 0.011 |
| torch.compile | 1.385 | 8.228 | 4.080 | 3.236 |
| JAX (jit) | 1.270 | 7.708 | 8.037 | 0.045 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,965.214 | 458.756 | 2,423.970 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,270.325 | 0.000 | 1,270.325 | 0 | 0 |

<!-- end measurements -->

## Bilateral filtering {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Smooth each pixel using weights based on distance and intensity.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/diverse_algorithms.py#L139) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 5.174 | 66.155 | 1.402 | 1.639 |
| Parakeet (2D comprehension) | 5.284 | 68.876 | 0.373 | 0.293 |
| PyTorch (CUDA eager) | 98.890 | — | 0.150 | — |
| PyTorch (CUDA torch.compile) | 28.463 | — | 3.701 | — |
| JAX (CUDA jit) | 13.362 | — | 12.001 | — |
| Numba (parallel) | — | 294.191 | — | 1.217 |
| PyTorch (shifted stencil) | — | 4,555.739 | — | 4.439 |
| PyTorch (torch.compile) | — | 1,462.031 | — | 16.190 |
| JAX (jit shifted stencil) | — | 1,015.337 | — | 1.406 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,205.791 | 163.300 | 1,369.091 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 203.516 | 159.293 | 362.809 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,555.146 | 0.000 | 1,555.146 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 216.626 | 0.000 | 216.626 | 0 | 0 |

<!-- end measurements -->

## Sinkhorn optimal transport {#sinkhorn-optimal-transport}

Compare storing a cost matrix with recomputing distances at each iteration.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/diverse_algorithms.py#L221) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.483 | 17.061 | 2.278 | 0.494 |
| Parakeet (streaming O(N) memory) | 48.973 | 82.777 | 0.664 | 0.588 |
| PyTorch (CUDA eager) | 15.680 | — | 0.228 | — |
| PyTorch (CUDA torch.compile) | 3.257 | — | 0.695 | — |
| JAX (CUDA jit) | 5.147 | — | 0.458 | — |
| Numba (parallel online) | — | 300.913 | — | 1.756 |
| PyTorch (cdist + logsumexp) | — | 143.484 | — | 0.295 |
| PyTorch (torch.compile) | — | 58.604 | — | 1.114 |
| JAX (jit + logsumexp) | — | 113.257 | — | 0.254 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,372.177 | 882.517 | 2,254.694 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 330.102 | 275.006 | 605.107 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 470.011 | 0.000 | 470.011 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 501.218 | 0.000 | 501.218 | 0 | 0 |

<!-- end measurements -->

## Lorenz trajectories {#lorenz-63-rk4-chaotic-ode-ensemble}

Integrate independent trajectories with fourth-order Runge–Kutta.
Each trajectory keeps its own state through the time loop.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/diverse_algorithms.py#L548) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1M × 500)

![Batched RK4 Lorenz ODE (1M × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.239 | 61.692 | 0.210 | 0.220 |
| Parakeet (array expressions) | 6.768 | 61.415 | 0.360 | 0.312 |
| PyTorch (CUDA eager) | 454.970 | — | 0.470 | — |
| PyTorch (CUDA torch.compile) | 20.118 | — | 1.526 | — |
| JAX (CUDA jit) | 10.962 | — | 0.241 | — |
| Numba (parallel) | — | 363.919 | — | 0.804 |
| PyTorch (vectorized RK4) | — | 3,857.088 | — | 9.944 |
| PyTorch (torch.compile) | — | 52.114 | — | 1.584 |
| JAX (jit + fori_loop) | — | 950.826 | — | 1.000 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 108.577 | 90.994 | 199.570 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 185.964 | 160.220 | 346.184 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 154.443 | 0.000 | 154.443 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 246.178 | 0.000 | 246.178 | 0 | 0 |

<!-- end measurements -->

## Logistic regression {#l2-regularized-logistic-regression}

Gradient descent runs 50 full-batch steps with L2 regularization.
Scikit-learn runs L-BFGS to convergence.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/diverse_algorithms.py#L372) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100k × 128, 50 steps)

![L2 Logistic Regression (100k × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 7.979 | 45.435 | 0.691 | 0.300 |
| Parakeet (autodiff) | 30.064 | 47.065 | 0.620 | 1.238 |
| Parakeet (closed-form grad) | 27.402 | 46.114 | 0.453 | 0.323 |
| PyTorch (CUDA autograd) | 37.956 | — | 0.097 | — |
| PyTorch (CUDA torch.compile) | 13.247 | — | 3.404 | — |
| JAX (CUDA jit + value_and_grad) | 8.489 | — | 1.037 | — |
| NumPy (vectorized GD) | — | 180.890 | — | 0.195 |
| Numba (parallel) | — | 33.129 | — | 1.193 |
| PyTorch (autograd GD) | — | 77.308 | — | 0.082 |
| PyTorch (torch.compile) | — | 46.122 | — | 1.547 |
| JAX (jit + value_and_grad) | — | 438.133 | — | 0.540 |
| scikit-learn (L-BFGS solver) | — | 133.078 | — | 0.125 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 272.022 | 383.221 | 655.243 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 287.993 | 287.095 | 575.088 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 233.743 | 180.375 | 414.118 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 250.378 | 0.000 | 250.378 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,186.191 | 0.000 | 1,186.191 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 273.611 | 0.000 | 273.611 | 0 | 0 |

<!-- end measurements -->

## Graphs and sequences {#sparse-graph-and-sequence-dynamic-programming}

Rank graph nodes, align time series and decode hidden states.
The Viterbi check covers both the final scores and the full state sequence.

[PageRank](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/diverse_algorithms.py#L61) · [Sequence alignment](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/diverse_algorithms.py#L422) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/diverse_suite.py#L200) · [`graph_sequence_gpu.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100k nodes, 2M edges)

![Sparse graph PageRank (100k nodes, 2M edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.800 | 6.353 | 0.355 | 1.195 |
| Parakeet (comprehension) | 4.149 | 6.872 | 0.331 | 0.154 |
| JAX (sorted segment sum) | 7.926 | — | 0.214 | — |
| CuPy (CSR SpMV) | 6.464 | — | 9.713 | — |
| PyTorch (CUDA sparse CSR mm) | 3.197 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 53.996 | — | 0.059 |
| Numba (parallel) | — | 4.329 | — | 1.244 |
| PyTorch (sparse CSR mm) | — | 9.235 | — | 0.013 |
| JAX (jit segment_sum) | — | 80.122 | — | 0.144 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 234.092 | 105.281 | 339.374 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 218.453 | 97.000 | 315.453 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,018.995 | 0.000 | 1,018.995 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 143.650 | 0.000 | 143.650 | 0 | 0 |

### Batched Dynamic Time Warping (1k × 128)

![Batched Dynamic Time Warping (1k × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.648 | 2.125 | 0.385 | 0.585 |
| Parakeet (comprehension) | 0.619 | 1.730 | 0.381 | 0.149 |
| JAX (batched anti-diagonals) | 4.616 | 93.387 | 0.137 | 0.171 |
| PyTorch (CUDA anti-diagonals) | 78.839 | — | 0.103 | — |
| PyTorch (CUDA torch.compile) | 10.189 | — | 1.825 | — |
| Numba (parallel) | — | 1.697 | — | 0.722 |
| NumPy (anti-diagonal batched) | — | 526.571 | — | 0.530 |
| PyTorch (anti-diagonal batched) | — | 141.345 | — | 0.146 |
| PyTorch (torch.compile) | — | 13.702 | — | 2.470 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 197.584 | 180.093 | 377.677 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 204.475 | 169.130 | 373.605 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 576.836 | 0.000 | 576.836 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 144.698 | 0.000 | 144.698 | 0 | 0 |

### Batched HMM Viterbi (8k × 128 × 16)

![Batched HMM Viterbi (8k × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 4.017 | 2.233 | 0.509 | 0.220 |
| Parakeet (comprehension) | 4.030 | 1.924 | 0.534 | 0.228 |
| JAX (jit + lax.scan) | 4.392 | 100.295 | 0.338 | 0.179 |
| PyTorch (CUDA batched vectorized) | 15.394 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.260 | — | 1.303 | — |
| NumPy (batched vectorized) | — | 1,968.598 | — | 1.973 |
| Numba (parallel) | — | 6.129 | — | 1.080 |
| PyTorch (batched vectorized) | — | 102.065 | — | 0.124 |
| PyTorch (torch.compile) | — | 69.922 | — | 0.871 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 225.810 | 271.173 | 496.984 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 238.667 | 283.244 | 521.911 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 209.997 | 0.000 | 209.997 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 221.741 | 0.000 | 221.741 | 0 | 0 |

<!-- end measurements -->

## Scientific computing {#scientific-computing-numba-benchmark-suite-32-core-cpu}

These six kernels cover pricing, fractals, particle forces, diffusion, smoothing and clustering.

[Kernels](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/scientific_suite.py#L56) · [Comparisons](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/scientific_suite.py#L473)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20M float64)

![Black-Scholes Option Pricing (20M float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.952 | 47.449 | 2.292 | 1.702 |
| Parakeet (comprehension) | 0.939 | 52.590 | 0.191 | 0.173 |
| Parakeet (elementwise map) | 0.940 | 47.459 | 0.193 | 0.164 |
| PyTorch (eager) | 7.529 | 625.359 | 0.079 | 0.709 |
| PyTorch (torch.compile) | 1.006 | 23.815 | 3.369 | 2.409 |
| JAX (jit) | 1.150 | 46.449 | 0.218 | 0.111 |
| NumPy (broadcast) | — | 1,814.507 | — | 1.815 |
| Numba (parallel) | — | 44.249 | — | 0.815 |
| Numba (1T) | — | 911.257 | — | 1.119 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,157.353 | 108.022 | 2,265.375 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 87.997 | 96.265 | 184.262 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 88.681 | 97.988 | 186.669 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,496.446 | 0.000 | 1,496.446 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 127.398 | 0.000 | 127.398 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 123.044 | 0.000 | 123.044 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.254 | 54.309 | 0.174 | 0.056 |
| Parakeet (comprehension) | 1.394 | 54.339 | 0.227 | 0.148 |
| PyTorch (eager) | 345.244 | 15,537.263 | 0.379 | 15.183 |
| PyTorch (torch.compile) | 58.937 | 4,410.646 | 0.734 | 5.106 |
| JAX (jit) | 61.942 | 1,758.552 | 0.154 | 1.794 |
| NumPy (vectorized) | — | 29,544.380 | — | 29.501 |
| Numba (parallel) | — | 128.059 | — | 0.592 |
| Numba (1T) | — | 1,655.517 | — | 1.819 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 84.371 | 83.593 | 167.964 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 136.155 | 84.038 | 220.193 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 89.821 | 0.000 | 89.821 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.378 | 2.199 | 0.363 | 0.003 |
| Parakeet (array expressions) | 0.388 | 5.429 | 0.358 | 0.137 |
| Parakeet (comprehension) | 0.437 | 5.561 | 0.360 | 0.146 |
| PyTorch (eager) | 16.949 | 2,446.105 | 0.032 | 2.537 |
| PyTorch (torch.compile) | 2.144 | 51.362 | 7.587 | 3.792 |
| JAX (jit) | 2.075 | 3,813.891 | 0.231 | 3.887 |
| NumPy (broadcast) | — | 7,515.301 | — | 7.483 |
| Numba (parallel) | — | 16.265 | — | 0.429 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 136.740 | 219.137 | 355.877 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 138.910 | 212.393 | 351.303 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 157.291 | 195.569 | 352.860 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 128.253 | 0.000 | 128.253 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 137.883 | 0.000 | 137.883 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.958 | 2.602 | 0.362 | 0.208 |
| Parakeet (per-cell loop) | 2.121 | 2.736 | 0.318 | 0.191 |
| Parakeet (comprehension) | 2.168 | 2.636 | 0.329 | 0.193 |
| PyTorch (eager) | 8.303 | 258.366 | 0.009 | 0.261 |
| PyTorch (torch.compile) | 1.715 | 5.099 | 0.702 | 0.755 |
| JAX (jit) | 8.720 | 418.945 | 0.101 | 0.446 |
| NumPy (slicing) | — | 487.068 | — | 0.526 |
| Numba (parallel) | — | 6.217 | — | 0.422 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 160.942 | 192.609 | 353.551 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 155.664 | 154.208 | 309.872 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 160.772 | 160.182 | 320.953 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 198.426 | 0.000 | 198.426 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 184.185 | 0.000 | 184.185 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 187.164 | 0.000 | 187.164 | 0 | 0 |

### Exponential Moving Average Scan (40M float32)

![Exponential Moving Average Scan (40M float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.171 | 16.315 | 0.301 | 0.009 |
| Parakeet (SciPy lfilter) | 2.172 | 18.514 | 0.314 | 0.126 |
| PyTorch (parallel scan) | 2.110 | 47.096 | 0.080 | 0.039 |
| PyTorch (torch.compile) | 1.833 | 20.259 | 1.543 | 1.478 |
| JAX (associative_scan) | 3.821 | 93.192 | 1.798 | 0.618 |
| SciPy (lfilter) | — | 222.227 | — | 0.222 |
| Numba (1T) | — | 153.190 | — | 0.263 |
| Numba (parallel) | — | 102.391 | — | 0.990 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 93.599 | 199.877 | 293.476 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 105.027 | 201.448 | 306.475 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 113.117 | 0.000 | 113.117 | 0 | 0 |

### K-Means Lloyd Step (1M × 32, K = 64)

![K-Means Lloyd Step (1M × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.902 | 23.245 | 0.724 | 0.288 |
| Parakeet (comprehension) | 2.887 | 23.179 | 0.776 | 0.274 |
| PyTorch (cdist + scatter) | 4.922 | 168.035 | 0.029 | 0.195 |
| PyTorch (torch.compile) | 2.074 | 145.215 | 1.911 | 1.703 |
| JAX (jit) | 4.927 | 47.480 | 0.600 | 0.094 |
| NumPy (matmul + add.at) | — | 682.977 | — | 0.689 |
| Numba (parallel) | — | 50.936 | — | 2.296 |
| scikit-learn (KMeans, 1 iter) | — | 168.300 | — | 0.194 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 320.069 | 389.700 | 709.769 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 315.510 | 447.635 | 763.145 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 259.571 | 0.000 | 259.571 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 247.474 | 0.000 | 247.474 | 0 | 0 |

<!-- end measurements -->

## Nested pooling {#18-nested-csr-log-pooling-and-gradient}

Compute a pooled objective and the gradient of each packed score. NumPy supplies a float64 reference.

[`segmented_normalization.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/segmented_normalization.py)

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.641 | 1.556 | 1.458 | 1.215 |
| Parakeet (NumPy np.maximum.at + np.add.at) | 10.145 | 13.206 | 0.681 | 0.458 |
| JAX jit (sorted segment reductions) | 1.239 | 34.990 | 0.429 | 0.265 |
| PyTorch (scatter_reduce + autograd) | 1.667 | 33.465 | 0.136 | 0.048 |
| Numba (parallel) | — | 6.825 | — | 1.556 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,156.213 | 272.618 | 1,428.830 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | A100 | 318.197 | 342.774 | 660.972 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,072.338 | 0.000 | 1,072.338 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | 32-core CPU | 436.943 | 0.000 | 436.943 | 0 | 0 |

<!-- end measurements -->

## 3D wavefronts {#19-n-dimensional-causal-wavefronts}

Each cell depends on three earlier neighbors. A serial float64 calculation
checks the final value and its directional derivative.

[`wavefront_stencils.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/wavefront_stencils.py)

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.147 | 4.050 | 0.328 | 0.006 |
| Parakeet (nested loop) | 6.535 | 7.058 | 0.359 | 0.276 |
| JAX jit (rolling hyperplane JVP) | 4.919 | 50.437 | 0.157 | 0.144 |
| PyTorch (rolling hyperplane JVP) | 239.559 | 185.106 | 0.242 | 0.185 |
| Numba (parallel wavefront JVP) | — | 9.731 | — | 0.010 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 161.022 | 153.347 | 314.370 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 200.663 | 142.686 | 343.348 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 264.530 | 0.000 | 264.530 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.412 | 2.634 | 0.360 | 0.003 |
| Parakeet (nested loop) | 3.772 | 5.541 | 0.313 | 0.240 |
| JAX jit (rolling hyperplanes) | 5.670 | 16.020 | 0.174 | 0.128 |
| PyTorch (rolling hyperplanes) | 121.052 | 91.219 | 0.218 | 0.097 |
| Numba (parallel wavefront) | — | 4.857 | — | 0.991 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 137.706 | 194.137 | 331.843 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 172.171 | 128.581 | 300.752 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 231.557 | 0.000 | 231.557 | 0 | 0 |

<!-- end measurements -->

## Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

Native inputs include conversion. Prepacked inputs start as arrays.
Salmon includes startup and file I/O. Isovar starts with host reads and
returns results to the host. OpenVax starts with preconstructed reads.

[`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/bio_algorithms.py#L192) · [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/bio_gallery.py#L152) · [`bio_extended.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/bio_extended.py#L85) · [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/patro_longread_rna.py#L329) · [`isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/examples/isovar_assembly.py#L698) · [`bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/bio_head_to_head.py#L157) · [`isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (800 × 128 bp)

![Affine-gap Gotoh scores (800 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 10.325 | 1.223 | 0.495 | 0.257 |
| Parakeet (full traceback) | 52.193 | 2.409 | 0.863 | 0.414 |
| Parakeet (Biotite sequences to score) | 20.026 | 8.501 | 0.577 | 0.352 |
| CuPy RawKernel (Gotoh affine DP) | 5.004 | — | 0.103 | — |
| Biopython (C PairwiseAligner) | — | 53.050 | — | 0.054 |
| Biotite (Cython align_optimal) | — | 89.823 | — | 0.091 |
| parasail (C SIMD) | — | 38.735 | — | 0.039 |
| Numba (parallel) | — | 1.162 | — | 1.031 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 300.030 | 177.679 | 477.708 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 568.712 | 232.098 | 800.810 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 337.622 | 210.717 | 548.339 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 252.604 | 0.000 | 252.604 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 407.087 | 0.000 | 407.087 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 340.393 | 0.000 | 340.393 | 0 | 0 |

### Edit distance (4k × 256 bp)

![Edit distance (4k × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.730 | 0.637 | 0.564 | 1.760 |
| Parakeet (naive DP) | 25.392 | 10.360 | 0.333 | 0.152 |
| Parakeet (list[str] to result) | 3.793 | 2.280 | 0.584 | 0.248 |
| Parakeet (pandas Arrow strings to result) | 2.789 | 1.335 | 0.278 | 0.185 |
| CuPy RawKernel (Myers 64-bit) | 0.263 | — | 0.158 | — |
| edlib (C++ Myers) | — | 25.199 | — | 0.025 |
| rapidfuzz (C++ SIMD) | — | 19.167 | — | 0.019 |
| Numba (parallel) | — | 6.002 | — | 1.570 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 205.073 | 186.949 | 392.022 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 169.632 | 131.448 | 301.079 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 359.072 | 211.400 | 570.473 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 264.233 | 1.434 | 265.667 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 1,616.463 | 0.000 | 1,616.463 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 138.729 | 0.000 | 138.729 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 241.504 | 0.000 | 241.504 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 179.795 | 0.000 | 179.795 | 0 | 0 |

### 2,048-bit Tanimoto 1-NN (512 × 32,768)

![2,048-bit Tanimoto 1-NN (512 × 32,768)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.869 | 3.986 | 0.740 | 0.305 |
| Parakeet (NumPy bitwise_count) | 1.443 | 5.503 | 1.526 | 0.293 |
| PyTorch (float32) | 5.487 | 59.669 | 0.137 | 0.107 |
| PyTorch (torch.compile float32) | 5.000 | 36.583 | 3.393 | 2.360 |
| JAX (jit float32) | 1.073 | 67.807 | 1.940 | 0.135 |
| RDKit (C++ BulkTanimoto) | — | 2,225.136 | — | 2.234 |
| Numba (parallel) | — | 16.892 | — | 0.905 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 157.619 | 574.092 | 731.711 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 170.952 | 1,342.857 | 1,513.809 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 298.617 | 0.000 | 298.617 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 279.480 | 0.000 | 279.480 | 0 | 0 |

### Batched Kabsch 3D RMSD (16k × 128 CA)

![Batched Kabsch 3D RMSD (16k × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 2.120 | 2.088 | 3.049 | 1.700 |
| Parakeet (comprehension) | 3.789 | 2.405 | 3.299 | 0.692 |
| Parakeet (Biotite atoms to result) | 8.265 | 2.966 | 3.089 | 0.661 |
| PyTorch (batched SVD) | 11.225 | 206.920 | 0.891 | 0.102 |
| JAX (jit batched SVD) | 9.519 | 19.464 | 0.919 | 0.147 |
| NumPy (batched SVD) | — | 232.529 | — | 0.229 |
| Biotite (batched f32) | — | 217.304 | — | 0.215 |
| Numba (parallel) | — | 2.254 | — | 3.459 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 389.532 | 2,647.025 | 3,036.557 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 403.820 | 2,880.676 | 3,284.496 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 396.433 | 2,656.301 | 3,052.734 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,695.667 | 0.000 | 1,695.667 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 686.398 | 0.000 | 686.398 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 655.211 | 0.000 | 655.211 | 0 | 0 |

### 6-channel BAM pileup (8M reads)

![6-channel BAM pileup (8M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 1.166 | 13.876 | 0.379 | 0.173 |
| Parakeet (NumPy np.add.at) | 0.735 | 30.099 | 0.257 | 0.172 |
| PyTorch (scatter_add) | 0.907 | 73.050 | 0.007 | 0.073 |
| JAX (jit scatter) | 1.110 | 106.549 | 0.070 | 0.133 |
| NumPy (6× bincount) | — | 277.877 | — | 0.278 |
| Numba (1T) | — | 87.740 | — | 0.299 |
| Numba (parallel) | — | 23.534 | — | 1.823 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 172.201 | 198.360 | 370.561 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 118.511 | 131.999 | 250.510 | 1 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 149.497 | 0.000 | 149.497 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 135.109 | 0.000 | 135.109 | 0 | 0 |

### Backbone Ramachandran dihedrals (2k × 256)

![Backbone Ramachandran dihedrals (2k × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.162 | 1.214 | 0.317 | 0.155 |
| Parakeet (comprehension) | 0.163 | 1.503 | 0.436 | 0.182 |
| Parakeet (array expressions) | 0.974 | 2.614 | 1.166 | 1.139 |
| Parakeet (Biotite atoms to result) | 7.630 | 3.456 | 1.929 | 0.965 |
| PyTorch (vectorized) | 0.769 | 237.867 | 0.007 | 0.232 |
| PyTorch (torch.compile) | 0.255 | 17.994 | 1.894 | 1.634 |
| JAX (jit) | 0.736 | 19.381 | 0.372 | 0.105 |
| NumPy (broadcast) | — | 185.676 | — | 0.207 |
| Biotite (dihedral) | — | 170.133 | — | 0.176 |
| Numba (parallel) | — | 1.412 | — | 0.805 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 181.747 | 126.695 | 308.442 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 268.346 | 159.190 | 427.535 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 783.998 | 364.058 | 1,148.056 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,361.781 | 540.022 | 1,901.803 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 149.830 | 0.000 | 149.830 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 177.134 | 0.000 | 177.134 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,128.126 | 0.000 | 1,128.126 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 954.631 | 0.000 | 954.631 | 0 | 0 |

### C-alpha contact map (8,192 atoms, d < 8 Å)

![C-alpha contact map (8,192 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.455 | 0.942 | 1.471 | 0.328 |
| Parakeet (comprehension) | 3.369 | 2.823 | 0.325 | 0.114 |
| Parakeet (pair filter) | 3.228 | 6.190 | 0.436 | 0.108 |
| Parakeet (Biotite atoms to result) | 6.784 | 5.250 | 0.353 | 0.133 |
| PyTorch (cdist + nonzero) | 3.522 | 143.641 | 0.042 | 0.161 |
| JAX (jit pairwise + nonzero) | 24.081 | 845.294 | 1.239 | 0.920 |
| SciPy (cKDTree.query_pairs) | — | 9.852 | — | 0.012 |
| Biotite (CellList) | — | 27.510 | — | 0.033 |
| Numba (parallel O(N^2)) | — | 35.449 | — | 1.026 |
| SciPy (cdist full matrix) | — | 426.854 | — | 0.424 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 498.406 | 955.879 | 1,454.285 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 156.801 | 159.084 | 315.885 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 174.310 | 251.253 | 425.564 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 178.317 | 161.867 | 340.184 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 323.351 | 0.000 | 323.351 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 107.365 | 0.000 | 107.365 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 98.538 | 0.000 | 98.538 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 119.098 | 0.000 | 119.098 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 1.897 | 3.019 | 0.346 | 0.141 |
| Parakeet (read comprehension) | 2.844 | 3.840 | 0.501 | 0.159 |
| Parakeet (FASTQ text pairs to result) | 7.887 | 8.197 | 0.336 | 0.146 |
| CuPy RawKernel (rolling 21-mer) | 0.691 | — | 1.204 | — |
| Numba (parallel rolling) | — | 90.600 | — | 3.223 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 171.761 | 167.358 | 339.119 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 220.554 | 271.492 | 492.046 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 191.055 | 130.620 | 321.675 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 134.141 | 0.000 | 134.141 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 151.219 | 0.000 | 151.219 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 133.306 | 0.000 | 133.306 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.440 | 0.430 | 0.846 | 0.357 |
| Parakeet (list[str] to result) | 8.312 | 1.501 | 0.240 | 0.161 |
| CuPy RawKernel (unitig scoring) | 3.312 | — | 0.223 | — |
| Numba (same unitig scoring, parallel) | — | 0.598 | — | 0.001 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 461.508 | 360.826 | 822.334 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 100.393 | 123.963 | 224.356 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 350.298 | 0.000 | 350.298 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 155.534 | 0.000 | 155.534 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.312 | 3.362 | 0.831 | 0.403 |
| Parakeet (k-mer + EM) | 13.459 | 20.458 | 0.661 | 0.388 |
| Parakeet (list[str] to abundance) | 26.769 | 15.755 | 0.864 | 0.479 |
| CuPy RawKernel (rolling EC + EM) | 4.982 | — | 1.139 | — |
| Numba (parallel EC + EM) | — | 9.860 | — | 3.852 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 581.452 | 222.632 | 804.084 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 432.954 | 149.716 | 582.670 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 631.058 | 181.483 | 812.541 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 396.048 | 0.000 | 396.048 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 363.407 | 0.000 | 363.407 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 456.073 | 0.000 | 456.073 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)

![Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 29.573 | 1.359 | 3.425 | 1.967 |
| Parakeet (joint pipeline) | 21.606 | 1.224 | 1.610 | 1.366 |
| CuPy RawKernel (partition + assemble + translate) | 8.039 | — | 0.426 | — |
| Numba (parallel, 32T) | — | 41.961 | — | 10.076 |
| isovar (openvax Python) | — | 8,453.704 | — | 8.540 |
| Python (pure reference) | — | 1,882.719 | — | 1.889 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,147.158 | 827.295 | 2,974.453 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,022.649 | 531.887 | 1,554.536 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,811.817 | 0.000 | 1,811.817 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,354.850 | 0.000 | 1,354.850 | 0 | 0 |

<!-- end measurements -->

## Packed sequences {#21-sub-byte-sequence-indexing}

Gather two-bit codes from a byte buffer with a three-item offset. An unpacked reference checks every code.

[`packed_sequences.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/packed_sequences.py)

<!-- measurements packed_sequences -->

### 2-bit gather (≈16.78M indices from 33M symbols)

![2-bit gather (≈16.78M indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.404 | 2.266 | 1.172 | 0.954 |
| Parakeet (plain indexing) | 0.396 | 2.384 | 0.141 | 0.087 |
| Parakeet (comprehension) | 0.396 | 2.233 | 0.085 | 0.087 |
| JAX jit (packed gather) | 0.394 | 9.291 | 0.102 | 0.067 |
| PyTorch (packed gather) | 1.638 | 79.957 | 0.090 | 0.081 |
| PyTorch (torch.compile) | 0.280 | 2.564 | 3.169 | 2.079 |
| Numba (parallel) | — | 2.137 | — | 0.507 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,085.685 | 60.513 | 1,146.198 | 0 | 0 |
    | Parakeet (plain indexing) | A100 | 84.203 | 52.620 | 136.823 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 80.827 | 0.322 | 81.149 | 1 | 0 |
    | Parakeet | 32-core CPU | 802.096 | 0.000 | 802.096 | 0 | 0 |
    | Parakeet (plain indexing) | 32-core CPU | 81.577 | 0.000 | 81.577 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 82.167 | 0.000 | 82.167 | 0 | 0 |

<!-- end measurements -->

## Sparse products and alignment coverage {#24-sparse-products-and-alignment-coverage}

Normalize sparse rows and multiply by 64 feature columns, or count aligned
bases after filtering reads. Arrow timings include validation and transfer.

[`columnar_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/columnar_inputs.py)

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (131,072 rows × 64 features)

![Row-normalized sparse product (131,072 rows × 64 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 2.691 | 4.087 | 0.412 | 0.176 |
| Parakeet (CSR comprehension) | 13.860 | 15.497 | 0.549 | 0.175 |
| CuPy sparse | 6.204 | — | 0.882 | — |
| PyTorch (sparse CSR) | 1.251 | 8.095 | 0.081 | 0.015 |
| JAX (jit segment_sum) | 11.365 | 369.837 | 0.146 | 0.332 |
| SciPy sparse | — | 337.298 | — | 0.346 |
| Numba (parallel) | — | 18.197 | — | 1.119 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 248.114 | 154.192 | 402.306 | 0 | 0 |
    | Parakeet (CSR comprehension) | A100 | 283.260 | 242.249 | 525.509 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 166.680 | 0.000 | 166.680 | 0 | 0 |
    | Parakeet (CSR comprehension) | 32-core CPU | 154.494 | 0.000 | 154.494 | 0 | 0 |

### Aligned-base coverage (262,144 records × 524,288 positions)

![Aligned-base coverage (262,144 records × 524,288 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 1.959 | 5.251 | 0.400 | 0.203 |
| Parakeet (NumPy arrays) | 3.030 | 2.558 | 0.821 | 0.300 |
| CuPy | 4.138 | — | 1.800 | — |
| Parakeet (Arrow batch to result) | 26.308 | 18.718 | 0.028 | 0.027 |
| PyTorch (eager) | 1.194 | 6.103 | 0.113 | 0.010 |
| JAX (jit) | 0.385 | 12.336 | 0.403 | 0.173 |
| NumPy | — | 23.291 | — | 0.031 |
| Numba (parallel) | — | 14.802 | — | 1.383 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 169.864 | 220.255 | 390.119 | 1 | 0 |
    | Parakeet (NumPy arrays) | A100 | 458.198 | 343.533 | 801.731 | 0 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 193.234 | 0.000 | 193.234 | 0 | 0 |
    | Parakeet (NumPy arrays) | 32-core CPU | 290.501 | 0.000 | 290.501 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Molecular workloads {#26-periodic-atomistic-and-molecular-workloads}

Find periodic neighbors in an argon lattice, then differentiate energies
on a fixed neighbor list. Fingerprint search runs separately on resident
data and on SMILES strings.

[`atomistic_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (4,096 atoms)

![Periodic neighbors (4,096 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.249 | 8.664 | 2.279 | 1.409 |
| CuPy | 6.348 | — | 1.779 | — |
| PyTorch (eager) | 6.309 | 324.717 | 0.184 | 0.367 |
| JAX (jit) | 7.865 | 330.802 | 2.103 | 0.948 |
| NumPy | — | 1,123.033 | — | 1.127 |
| Numba (parallel) | — | 5.784 | — | 1.845 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,692.604 | 545.447 | 2,238.052 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,252.482 | 0.000 | 1,252.482 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.437 | 0.548 | 1.723 | 0.238 |
| Parakeet (NumPy + value_and_grad) | 0.436 | 0.553 | 0.226 | 0.242 |
| CuPy | 0.562 | — | 1.071 | — |
| PyTorch (autograd) | 1.101 | 2.595 | 0.122 | 0.006 |
| JAX (jit value_and_grad) | 0.235 | 1.676 | 0.236 | 0.129 |
| NumPy | — | 12.263 | — | 0.013 |
| Numba (parallel) | — | 0.080 | — | 1.426 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,355.894 | 357.921 | 1,713.815 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | A100 | 215.713 | 1.688 | 217.401 | 6 | 0 |
    | Parakeet | 32-core CPU | 231.464 | 0.000 | 231.464 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | 32-core CPU | 237.597 | 0.000 | 237.597 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.246 | 0.393 | 0.326 | 0.191 |
| Parakeet (NumPy np.add.at) | 0.237 | 0.491 | 0.278 | 0.175 |
| CuPy | 0.337 | — | 0.337 | — |
| PyTorch (eager) | 0.245 | 1.038 | 0.011 | 0.001 |
| PyTorch (torch.compile) | 0.077 | 11.996 | 3.968 | 2.302 |
| JAX (jit) | 0.163 | 1.393 | 0.090 | 0.049 |
| NumPy | — | 7.806 | — | 0.009 |
| Numba (parallel) | — | 0.065 | — | 0.659 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 168.003 | 149.326 | 317.329 | 2 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 150.727 | 119.584 | 270.311 | 3 | 0 |
    | Parakeet | 32-core CPU | 186.752 | 0.000 | 186.752 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 170.368 | 0.000 | 170.368 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.482 | 1.065 | 0.573 | 0.363 |
| Parakeet (NumPy np.add.at + value_and_grad) | 0.477 | 1.243 | 0.538 | 0.373 |
| CuPy | 0.974 | — | 0.002 | — |
| PyTorch (autograd) | 1.328 | 4.138 | 0.003 | 0.124 |
| JAX (jit value_and_grad) | 0.229 | 2.980 | 0.188 | 0.086 |
| NumPy | — | 22.807 | — | 0.026 |
| Numba (parallel) | — | 0.145 | — | 1.219 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 312.771 | 249.524 | 562.295 | 2 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | A100 | 285.462 | 242.191 | 527.653 | 6 | 0 |
    | Parakeet | 32-core CPU | 357.566 | 0.000 | 357.566 | 0 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | 32-core CPU | 365.698 | 0.000 | 365.698 | 0 | 0 |

### Graph message passing (8,192 mols × 64 features)

![Graph message passing (8,192 mols × 64 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.220 | 4.841 | 0.371 | 0.137 |
| Parakeet (NumPy np.add.at) | 0.325 | 1.911 | 0.241 | 0.133 |
| CuPy | 0.179 | — | 0.344 | — |
| PyTorch (eager) | 0.141 | 0.908 | 0.002 | 0.003 |
| PyTorch (torch.compile) | 0.120 | 0.988 | 0.711 | 0.779 |
| JAX (jit) | 0.257 | 2.848 | 1.686 | 0.058 |
| NumPy | — | 40.409 | — | 0.044 |
| Numba (parallel) | — | 82.523 | — | 2.703 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 140.295 | 136.411 | 276.706 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 126.522 | 107.034 | 233.556 | 1 | 0 |
    | Parakeet | 32-core CPU | 127.154 | 0.000 | 127.154 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 127.494 | 0.000 | 127.494 | 0 | 0 |

### Resident fingerprint query (65,536 molecules)

![Resident fingerprint query (65,536 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.109 | 0.114 | 0.197 | 0.093 |
| Parakeet (NumPy bitwise_count) | 0.107 | 0.114 | 0.199 | 0.092 |
| RDKit bulk (CPU) | 8.911 | 6.128 | 0.010 | 0.007 |
| PyTorch (LUT popcount) | 1.375 | 68.303 | 0.027 | 0.060 |
| PyTorch (torch.compile) | 0.107 | 2.855 | 0.879 | 0.982 |
| JAX (jit popcount) | 0.177 | 0.165 | 0.072 | 0.057 |
| Numba (parallel) | — | 5.998 | — | 0.539 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 88.349 | 103.206 | 191.555 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 90.642 | 103.194 | 193.836 | 0 | 0 |
    | Parakeet | 32-core CPU | 89.025 | 0.000 | 89.025 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 88.696 | 0.000 | 88.696 | 0 | 0 |

### SMILES to fingerprint similarities (1,024 molecules)

![SMILES to fingerprint similarities (1,024 molecules)](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 47.501 | 30.411 | 0.110 | 0.031 |
| RDKit parse and bulk (CPU) | 30.279 | 19.382 | 0.031 | 0.020 |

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

[`pandas.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/parakeet/pandas.py) · [`pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/pandas_suite.py#L288)

<!-- measurements pandas -->

### Salary statistics by department (5M rows, 64 groups)

![Salary statistics by department (5M rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.495 | 1.376 | 0.484 | 0.996 |
| Parakeet (pandas, dense keys) | 0.662 | 1.924 | 0.417 | 0.325 |
| Parakeet (SeriesGroupBy .agg) | 0.670 | 1.921 | 0.168 | 0.220 |
| Parakeet (pandas, dynamic keys) | 2.251 | 3.045 | 0.794 | 0.382 |
| Parakeet (direct pd.DataFrame) | 21.245 | 3.936 | 0.409 | 0.264 |
| cuDF (GPU) | 9.736 | — | 0.119 | — |
| pandas (eager) | — | 141.564 | — | 0.150 |
| Polars | — | 20.658 | — | 0.040 |
| DuckDB | — | 6.744 | — | 0.011 |
| Numba (parallel) | — | 18.965 | — | 1.864 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 201.227 | 254.544 | 455.771 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 155.844 | 253.437 | 409.281 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 158.742 | 1.579 | 160.322 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 365.634 | 410.720 | 776.353 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 367.268 | 5.383 | 372.651 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 850.290 | 0.000 | 850.290 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 318.867 | 0.000 | 318.867 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 214.322 | 0.000 | 214.322 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 372.052 | 0.000 | 372.052 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 253.544 | 0.000 | 253.544 | 0 | 0 |

### Multi-Key GroupBy (5M rows, 512 groups)

![Multi-Key GroupBy (5M rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.610 | 5.518 | 1.872 | 1.489 |
| Parakeet (direct pd.DataFrame) | 30.016 | 6.564 | 1.330 | 0.007 |
| cuDF (GPU) | 7.827 | — | 0.017 | — |
| pandas (eager) | — | 196.780 | — | 0.210 |
| Polars | — | 20.678 | — | 0.023 |
| DuckDB | — | 7.246 | — | 0.008 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,488.821 | 351.046 | 1,839.867 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,265.277 | 7.337 | 1,272.614 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,467.578 | 0.000 | 1,467.578 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Left Join + Sort + Top-50 (2M rows, string col)

![Left Join + Sort + Top-50 (2M rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.546 | 2.399 | 0.754 | 0.320 |
| Parakeet (direct pd.DataFrame) | 12.665 | 4.492 | 0.476 | 0.293 |
| cuDF (GPU) | 17.499 | — | 0.053 | — |
| pandas (eager) | — | 61.534 | — | 0.072 |
| Polars | — | 25.416 | — | 0.049 |
| DuckDB | — | 4.764 | — | 0.007 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 439.463 | 292.262 | 731.725 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 440.181 | 5.200 | 445.381 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 309.714 | 0.000 | 309.714 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 280.651 | 0.000 | 280.651 | 0 | 0 |

### merge_asof Backward Join (2M × 2M)

![merge_asof Backward Join (2M × 2M)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.335 | 3.892 | 0.191 | 0.133 |
| Parakeet (direct pd.DataFrame) | 22.216 | 4.731 | 0.152 | 0.005 |
| pandas (eager) | — | 41.323 | — | 0.048 |
| Polars | — | 21.566 | — | 0.030 |
| DuckDB | — | 36.976 | — | 0.064 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 102.028 | 82.453 | 184.481 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 103.546 | 0.575 | 104.121 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 124.928 | 0.000 | 124.928 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5M rows)

![Time-Series Rolling + EWM + Returns (5M rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.933 | 2.672 | 0.962 | 0.566 |
| Parakeet (direct pd.Series) | 34.806 | 3.005 | 0.675 | 0.533 |
| cuDF (GPU) | 9.920 | — | 0.075 | — |
| pandas (eager) | — | 204.632 | — | 0.202 |
| Polars | — | 99.655 | — | 0.138 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 553.004 | 394.645 | 947.650 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 554.107 | 4.653 | 558.760 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 554.578 | 0.000 | 554.578 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 523.266 | 0.000 | 523.266 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5M rows)

![EWM(span=19) Mean/Std + Expanding (5M rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.023 | 6.242 | 1.143 | 0.503 |
| Parakeet (direct pd.Series) | 43.629 | 6.527 | 0.729 | 0.490 |
| cuDF (GPU) | 19.081 | — | 4.450 | — |
| pandas (eager) | — | 342.337 | — | 0.336 |
| Polars | — | 68.550 | — | 0.079 |
| Numba (1T) | — | 78.730 | — | 0.420 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 564.384 | 557.940 | 1,122.325 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 570.936 | 6.076 | 577.013 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 479.336 | 0.000 | 479.336 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 471.282 | 0.000 | 471.282 | 0 | 0 |

### String .str Pipeline (1M rows, 4 ops)

![String .str Pipeline (1M rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.456 | 1.104 | 0.244 | 0.111 |
| Parakeet (direct pd.Series Arrow) | 10.555 | 1.340 | 0.145 | 0.094 |
| cuDF (GPU) | 2.412 | — | 0.008 | — |
| pandas (eager, object str) | — | 87.964 | — | 0.094 |
| pandas (eager, pyarrow str) | — | 90.418 | — | 0.097 |
| Polars | — | 101.559 | — | 0.112 |
| PyArrow (compute) | — | 83.586 | — | 0.086 |
| DuckDB | — | 82.892 | — | 0.081 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 121.402 | 115.551 | 236.953 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 126.732 | 0.811 | 127.543 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 106.401 | 0.000 | 106.401 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 89.269 | 0.000 | 89.269 | 0 | 0 |

### Clean + Clip + Between + Rank (2M rows, 10% nulls)

![Clean + Clip + Between + Rank (2M rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.724 | 8.659 | 0.577 | 0.177 |
| Parakeet (direct pd.Series Float64) | 19.691 | 12.986 | 0.249 | 0.138 |
| cuDF (GPU) | 8.642 | — | 0.020 | — |
| pandas (eager) | — | 297.444 | — | 0.298 |
| Polars | — | 64.839 | — | 0.085 |
| DuckDB | — | 115.942 | — | 0.140 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 200.125 | 366.036 | 566.161 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 201.907 | 2.460 | 204.367 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 162.296 | 0.000 | 162.296 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 120.634 | 0.000 | 120.634 | 0 | 0 |

### cut Binning + GroupBy (5M rows, 10 bins)

![cut Binning + GroupBy (5M rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.603 | 10.781 | 0.351 | 0.150 |
| Parakeet (direct pd.DataFrame) | 18.458 | 10.341 | 0.214 | 0.145 |
| cuDF (GPU) | 11.933 | — | 0.598 | — |
| pandas (eager) | — | 222.970 | — | 0.227 |
| Polars | — | 274.798 | — | 0.283 |
| DuckDB | — | 10.738 | — | 0.013 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 187.157 | 157.078 | 344.235 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 187.088 | 0.916 | 188.004 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 139.443 | 0.000 | 139.443 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 131.593 | 0.000 | 131.593 | 0 | 0 |

### Portfolio valuation (20M positions)

![Portfolio valuation (20M positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet ([`@par.record`](api.md#parakeet.record) class) | 0.475 | 4.111 | 0.190 | 0.128 |
| Parakeet (Python @dataclass) | 0.477 | 4.107 | 0.094 | 0.123 |
| PyTorch (eager) | 2.717 | 108.041 | 0.048 | 0.125 |
| PyTorch (torch.compile) | 0.400 | 1.961 | 3.514 | 2.052 |
| JAX (jit) | 0.523 | 7.272 | 0.446 | 0.044 |
| Python class + NumPy (eager) | — | 321.968 | — | 0.344 |
| Numba (parallel) | — | 8.002 | — | 0.378 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | A100 | 88.708 | 94.995 | 183.703 | 0 | 0 |
    | Parakeet (Python @dataclass) | A100 | 87.833 | 0.434 | 88.266 | 1 | 0 |
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | 32-core CPU | 116.824 | 0.000 | 116.824 | 0 | 0 |
    | Parakeet (Python @dataclass) | 32-core CPU | 115.580 | 0.000 | 115.580 | 0 | 0 |

### Idiomatic GC-Content (200M DNA bases)

![Idiomatic GC-Content (200M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.885 | 7.630 | 0.169 | 0.097 |
| Parakeet (Alphabet LUT) | 0.897 | 3.537 | 0.151 | 0.123 |
| Parakeet (loop) | 0.415 | 1.735 | 0.177 | 0.114 |
| PyTorch (eager) | 3.746 | 174.309 | 0.059 | 0.174 |
| PyTorch (torch.compile) | 0.386 | 36.452 | 0.417 | 0.787 |
| JAX (jit) | 0.324 | 214.719 | 0.254 | 0.176 |
| NumPy (broadcast) | — | 229.256 | — | 0.232 |
| Numba (parallel) | — | 1.446 | — | 0.345 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 81.015 | 82.056 | 163.071 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 71.855 | 75.749 | 147.604 | 0 | 0 |
    | Parakeet (loop) | A100 | 83.747 | 88.564 | 172.311 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 86.408 | 0.000 | 86.408 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 118.199 | 0.000 | 118.199 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 108.776 | 0.000 | 108.776 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.462 | 1.506 | 1.612 | 0.814 |
| Parakeet (native pandas inputs) | 4.739 | 1.686 | 0.006 | 0.002 |
| cuDF (GPU) | 24.027 | — | 0.028 | — |
| pandas (eager) | — | 2.968 | — | 0.004 |
| Polars | — | 7.641 | — | 0.011 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,274.366 | 303.495 | 1,577.861 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 807.076 | 0.000 | 807.076 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (4M and 6M rows)

![Outer alignment of default ranges (4M and 6M rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.151 | 1.778 | 0.312 | 0.134 |
| Parakeet (native pandas inputs) | 64.703 | 2.083 | 0.094 | 0.002 |
| cuDF (GPU) | 55.412 | — | 0.056 | — |
| pandas (eager) | — | 140.041 | — | 0.143 |
| Polars | — | 19.036 | — | 0.041 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 147.226 | 73.762 | 220.988 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 123.737 | 0.000 | 123.737 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5M rows)

![Static query and column arithmetic (5M rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.361 | 1.419 | 0.300 | 0.144 |
| Parakeet (native pandas input) | 22.358 | 2.083 | 0.024 | 0.002 |
| cuDF (GPU) | 4.133 | — | 0.006 | — |
| pandas (eager) | — | 60.548 | — | 0.092 |
| Polars | — | 3.206 | — | 0.005 |
| DuckDB | — | 12.858 | — | 0.021 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 106.064 | 187.325 | 293.389 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 139.034 | 0.000 | 139.034 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (20M rows)

![Dictionary-encoded indicator columns (20M rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.715 | 0.281 | 0.612 | 0.320 |
| Parakeet (native categorical input) | 17.601 | 0.546 | 0.233 | 0.002 |
| cuDF (GPU) | 9.135 | — | 0.013 | — |
| pandas (eager) | — | 141.729 | — | 0.145 |
| Polars | — | 5.068 | — | 0.006 |
| DuckDB | — | 218.521 | — | 0.205 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 460.168 | 130.659 | 590.828 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 192.577 | 1.086 | 193.663 | 5 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 314.268 | 0.000 | 314.268 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Climate arrays {#23-labeled-climate-arrays}

Align fields by dimension name, then compute temperature changes or spatial
means. Resident arrays omit xarray metadata handling.

[`labeled_arrays.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/labeled_arrays.py)

<!-- measurements labeled_arrays -->

### Weighted temperature differences (192 × 512 × 512)

![Weighted temperature differences (192 × 512 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.049 | 3.799 | 1.544 | 1.061 |
| Parakeet (resident arrays) | 0.621 | 3.213 | 0.127 | 0.150 |
| xarray with CuPy | 1.601 | — | 0.307 | — |
| JAX (jit) | 0.341 | 76.462 | 0.646 | 0.115 |
| PyTorch (eager) | 1.197 | 38.288 | 0.041 | 0.042 |
| PyTorch (torch.compile) | 0.207 | 8.985 | 3.915 | 2.255 |
| xarray with NumPy | — | 200.688 | — | 0.191 |
| Numba (parallel) | — | 11.844 | — | 0.873 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,171.063 | 331.878 | 1,502.941 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 117.450 | 0.801 | 118.250 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 906.702 | 0.000 | 906.702 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 142.503 | 0.000 | 142.503 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (512 × 512 × 384)

![Datetime range and 4 × 3 spatial means (512 × 512 × 384)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.925 | 2.856 | 0.767 | 0.282 |
| Parakeet (resident arrays) | 0.250 | 1.702 | 0.273 | 0.178 |
| xarray with CuPy | 1.968 | — | 0.169 | — |
| JAX (jit) | 0.553 | 55.975 | 0.521 | 0.073 |
| PyTorch (eager) | 1.741 | 56.168 | 0.077 | 0.060 |
| PyTorch (torch.compile) | 0.287 | 20.478 | 1.241 | 0.838 |
| xarray with NumPy | — | 644.594 | — | 0.657 |
| Numba (parallel) | — | 1.000 | — | 0.571 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 413.124 | 343.680 | 756.804 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 110.738 | 157.010 | 267.748 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 275.498 | 0.000 | 275.498 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 172.888 | 0.000 | 172.888 | 0 | 0 |

<!-- end measurements -->

## Posting indexes {#25-typed-posting-indexes}

Build an index of distinct values per key and return query sums to the host.
CUDA timings include transfers. Python sets provide the reference.

[`local_containers.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.394 | 0.864 | 6.946 | 1.464 |
| CuPy | 1.894 | — | 0.925 | — |
| PyTorch (unique + bincount) | 2.319 | 4.290 | 0.140 | 0.008 |
| JAX (jit sort + segment_sum) | 1.727 | 8.036 | 0.147 | 0.178 |
| NumPy | — | 36.844 | — | 0.041 |
| Numba (parallel) | — | 0.292 | — | 2.042 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,931.154 | 465.538 | 2,396.692 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,321.509 | 0.000 | 1,321.509 | 0 | 0 |

<!-- end measurements -->

## Variable-length inputs {#27-irregular-histories-token-counts-and-grouped-products}

Multiply matrices of varying height, sum matching events in each history’s
last 50 ticks or count non-padding tokens. Inputs include empty groups.

[`ragged_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (128 groups, 512 × 256 weights)

![Packed grouped products (128 groups, 512 × 256 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.834 | 5.047 | 1.310 | 1.071 |
| Parakeet (per-group loop) | 19.575 | 4.971 | 1.442 | 0.112 |
| JAX ragged_dot | 10.487 | 258.578 | 7.751 | 0.284 |
| PyTorch (grouped matmul) | 4.340 | 5.313 | 0.031 | 0.014 |
| Numba (parallel) | — | 19.998 | — | 0.705 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,130.017 | 155.318 | 1,285.335 | 0 | 0 |
    | Parakeet (per-group loop) | A100 | 279.922 | 1,129.905 | 1,409.827 | 0 | 0 |
    | Parakeet | 32-core CPU | 922.363 | 0.000 | 922.363 | 0 | 0 |
    | Parakeet (per-group loop) | 32-core CPU | 100.464 | 0.000 | 100.464 | 0 | 0 |

### Windowed event sums (524,288 histories)

![Windowed event sums (524,288 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.552 | 2.597 | 0.937 | 0.762 |
| Parakeet (comprehension) | 0.528 | 2.482 | 0.213 | 0.124 |
| CuPy | 2.577 | — | 0.640 | — |
| PyTorch (eager) | 2.340 | 91.426 | 0.105 | 0.148 |
| PyTorch (torch.compile) | 1.774 | 55.675 | 3.462 | 2.338 |
| JAX (jit) | 1.208 | 59.330 | 0.443 | 0.106 |
| NumPy | — | 169.725 | — | 0.176 |
| Numba (parallel) | — | 2.329 | — | 0.602 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 870.115 | 60.640 | 930.755 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 114.082 | 92.610 | 206.692 | 0 | 0 |
    | Parakeet | 32-core CPU | 753.653 | 0.000 | 753.653 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 118.441 | 0.000 | 118.441 | 0 | 0 |

### Non-padding token counts (524,288 rows)

![Non-padding token counts (524,288 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.241 | 0.426 | 0.158 | 0.093 |
| Parakeet (comprehension) | 0.239 | 0.418 | 0.091 | 0.092 |
| CuPy | 1.608 | — | 0.212 | — |
| PyTorch (eager) | 1.310 | 55.921 | 0.009 | 0.056 |
| PyTorch (torch.compile) | 1.323 | 56.090 | 0.316 | 0.720 |
| JAX (jit) | 1.051 | 53.890 | 0.053 | 0.082 |
| NumPy | — | 70.908 | — | 0.071 |
| Numba (parallel) | — | 1.177 | — | 0.335 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 87.392 | 65.525 | 152.917 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 85.655 | 0.309 | 85.964 | 1 | 0 |
    | Parakeet | 32-core CPU | 89.392 | 0.000 | 89.392 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 88.509 | 0.000 | 88.509 | 0 | 0 |

<!-- end measurements -->

## JSON parsing {#28-data-parallel-json-and-ndjson-parsing}

Locate structural characters, parse log lines into typed columns or extract
nested fields. The checks use NumPy for structural positions and Python’s
`json.loads` for field values.

[`json_parsing.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300k nested objects)

![JSON structural indexing (22.6 MB, 300k nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.549 | 60.140 | 1.759 | 1.143 |
| CuPy (vectorized) | 10.785 | — | 1.181 | — |
| PyTorch (CUDA vectorized) | 114.026 | — | 0.251 | — |
| JAX (jit associative_scan) | 7.974 | 235.260 | 4.685 | 0.487 |
| NumPy (vectorized) | — | 590.651 | — | 0.604 |
| PyTorch (vectorized) | — | 495.868 | — | 0.473 |
| Numba (serial scan) | — | 91.868 | — | 0.522 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,199.241 | 525.008 | 1,724.249 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 947.481 | 0.000 | 947.481 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500k records)

![NDJSON log to typed columns (27.7 MB, 500k records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.681 | 3.040 | 1.176 | 0.861 |
| CuPy RawKernel (parallel line parse) | 0.809 | — | 0.080 | — |
| cuDF (GPU read_json) | 30.567 | — | 0.120 | — |
| Python (json.loads) | — | 1,568.314 | — | 1.522 |
| orjson (loads) | — | 489.264 | — | 0.448 |
| pandas (read_json) | — | 771.289 | — | 0.796 |
| PyArrow (read_json) | — | 26.642 | — | 0.035 |
| Polars (read_ndjson) | — | 16.284 | — | 0.035 |
| Numba (parallel) | — | 18.716 | — | 2.880 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 1,005.581 | 158.585 | 1,164.166 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 852.245 | 0.000 | 852.245 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300k records)

![Nested JSON array extraction (22.6 MB, 300k records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.209 | 64.288 | 0.989 | 0.471 |
| Python (json.loads + extract) | 865.848 | 640.310 | 0.882 | 0.660 |
| orjson (loads + extract) | 622.808 | 463.037 | 0.624 | 0.459 |
| pandas (json_normalize) | — | 2,446.438 | — | 2.486 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 704.100 | 258.075 | 962.175 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 400.410 | 0.000 | 400.410 | 0 | 0 |

<!-- end measurements -->

## Appendix · Compiler measurements {#compiler-measurements}

### Planning matrix and graph operations {#17-distributive-index-network-planning}

Compare automatic planning, unplanned execution and hand-factored JAX.
The graph tasks test reachability and minimum bottleneck cost over two edges.
The projected moments compare direct PTX with NVRTC.

[`index_networks.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/index_networks.py)

<!-- measurements index_networks -->

#### Four matrix factors and one vector (width 4,096)

![Four matrix factors and one vector (width 4,096)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.338 | 2.676 | 2.276 | 1.659 |
| Parakeet (source order) | 0.337 | 2.676 | 0.181 | 0.076 |
| JAX jit (factored) | 0.379 | 5.794 | 0.638 | 0.052 |
| PyTorch (factored) | 0.254 | 2.468 | 0.001 | 0.004 |
| PyTorch (torch.compile) | 0.244 | 2.469 | 2.718 | 2.185 |
| Numba (factored) | — | 2.401 | — | 0.596 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,935.929 | 310.775 | 2,246.704 | 0 | 0 |
    | Parakeet (source order) | A100 | 171.381 | 0.965 | 172.346 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,507.901 | 0.000 | 1,507.901 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 69.737 | 0.000 | 69.737 | 0 | 0 |

#### Boolean reachability (2,048 × 1,024 × 1,536)

![Boolean reachability (2,048 × 1,024 × 1,536)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.113 | 0.154 | 0.482 | 0.177 |
| Parakeet (source order) | 16.380 | 0.096 | 0.388 | 0.104 |
| JAX jit (factored) | 0.152 | 0.598 | 0.153 | 0.044 |
| PyTorch (factored) | 0.069 | 0.140 | 0.025 | 0.002 |
| PyTorch (torch.compile) | 0.069 | 0.305 | 0.606 | 0.855 |
| Numba (parallel) | — | 0.077 | — | 0.613 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 132.291 | 343.192 | 475.484 | 0 | 0 |
    | Parakeet (source order) | A100 | 105.444 | 260.544 | 365.988 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 174.171 | 0.000 | 174.171 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 101.286 | 0.000 | 101.286 | 0 | 0 |

#### Minimum bottleneck cost (2,048 × 1,024 × 1,536)

![Minimum bottleneck cost (2,048 × 1,024 × 1,536)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.121 | 0.050 | 0.515 | 0.121 |
| Parakeet (source order) | 19.422 | 18.964 | 0.442 | 0.126 |
| JAX jit (factored) | 0.151 | 1.502 | 0.151 | 0.044 |
| PyTorch (factored) | 0.065 | 0.141 | 0.030 | 0.001 |
| PyTorch (torch.compile) | 0.068 | 0.051 | 0.396 | 0.707 |
| Numba (parallel) | — | 0.036 | — | 0.804 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 136.584 | 370.806 | 507.390 | 0 | 0 |
    | Parakeet (source order) | A100 | 106.766 | 309.692 | 416.458 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 117.684 | 0.000 | 117.684 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 104.153 | 0.000 | 104.153 | 0 | 0 |

#### Shared input projections (32,768 rows, widths 512 / 385 / 256)

![Shared input projections (32,768 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 2.299 | 12.839 | 0.319 | 0.094 |
| Parakeet (separate projections) | 2.304 | 13.182 | 0.175 | 0.088 |
| JAX jit (factored) | 3.563 | 49.017 | 8.167 | 0.100 |
| PyTorch (factored) | 2.900 | 22.653 | 0.006 | 0.016 |
| PyTorch (torch.compile) | 2.697 | 22.634 | 0.697 | 0.747 |
| Numba (factored) | — | 24.781 | — | 0.476 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 141.828 | 3.836 | 145.664 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 150.632 | 9.994 | 160.626 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 74.615 | 0.000 | 74.615 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 68.335 | 0.000 | 68.335 | 0 | 0 |

#### Two projected moments (256 × 512 × 512)

![Two projected moments (256 × 512 × 512)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.643 | 7.457 | 0.156 | 0.138 |
| Parakeet (NVRTC) | 0.663 | Not run on this backend | 0.188 | — |
| JAX jit | 0.579 | 7.585 | 0.461 | 0.022 |
| PyTorch (eager) | 1.492 | 47.005 | 0.014 | 0.045 |
| PyTorch (torch.compile) | 0.424 | 15.552 | 0.635 | 0.783 |
| Numba (parallel) | — | 83.665 | — | 0.695 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 93.747 | 57.221 | 150.968 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 92.687 | 89.660 | 182.347 | 0 | 0 |
    | Parakeet | 32-core CPU | 127.877 | 0.000 | 127.877 | 0 | 0 |

<!-- end measurements -->

### Dictionary labels {#20-dictionary-label-comparisons}

Host columns include conversion and transfer. Resident inputs already
contain integer codes, validity masks and labels. Both paths check all 64M results.

[`dictionary_columns.py`](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/dictionary_columns.py)

<!-- measurements dictionary_columns -->

#### Dictionary equality from native host columns (64M rows)

![Dictionary equality from native host columns (64M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 27.221 | 1.264 | 1.434 | 1.048 |
| Parakeet (Arrow input) | 101.347 | 51.058 | 0.486 | 0.247 |
| cuDF (GPU Categorical) | 7.391 | — | 0.038 | — |
| pandas Categorical | — | 14.860 | — | 0.016 |
| PyArrow (compute) | — | 1,246.004 | — | 1.196 |
| Polars (Categorical) | — | 27.019 | — | 0.035 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,207.442 | 120.644 | 1,328.086 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 214.165 | 125.763 | 339.928 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 850.746 | 0.000 | 850.746 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 191.208 | 0.000 | 191.208 | 0 | 0 |

#### Dictionary equality from resident integer codes (64M rows)

![Dictionary equality from resident integer codes (64M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.308 | 1.194 | 0.209 | 0.085 |
| JAX jit (static dictionary) | 0.326 | 8.757 | 0.089 | 0.049 |
| PyTorch (static dictionary) | 0.264 | 10.034 | 0.036 | 0.009 |
| PyTorch (torch.compile) | 0.188 | 25.281 | 2.968 | 2.177 |
| Numba (parallel) | — | 5.530 | — | 0.506 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 139.620 | 66.117 | 205.737 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 81.152 | 0.000 | 81.152 | 0 | 0 |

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
| Parakeet (NumPy style) · untiled | 9.443 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.681 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 9.536 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.754 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.297 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.752 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.508 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.802 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.344 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.957 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.755 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.979 | — | 3,168.0 | 16.0 |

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
| Parakeet (array expressions) | 0.162 | 1.112 |
| Parakeet (comprehension) | 0.060 | 0.266 |
| Parakeet (parallel primitives) | 0.132 | 0.268 |
| Parakeet (mapped kernel) | 0.085 | 0.261 |
| Parakeet (for loop) | 0.065 | 0.267 |
| Numba (parallel) | 0.081 | 0.736 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.186 | 0.004 |
| scikit-learn (brute) | 3.379 | 0.011 |
| PyKeOps | 0.067 | 5.409 |
| NumPy | 7.246 | 0.009 |
| PyTorch (cdist) | 66.009 | 0.054 |
| torch.compile | 0.092 | 3.067 |
| PyTorch (blocked GEMM) | 62.431 | 0.055 |
| torch.compile (blocked GEMM) | 14.994 | 0.119 |
| JAX jit (blocked GEMM) | 0.300 | 0.076 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 972.652 | 0.000 | 972.652 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 262.966 | 0.000 | 262.966 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 265.663 | 0.000 | 265.663 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 257.940 | 0.000 | 257.940 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 263.391 | 0.000 | 263.391 | 0 | 0 |

#### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.461 | 1.188 |
| Parakeet (nn helpers) | 0.316 | 0.097 |
| Parakeet (comprehension) | 0.101 | 0.347 |
| Parakeet (parallel primitives) | 0.380 | 0.092 |
| Parakeet (for loop) | 0.361 | 0.181 |
| Numba (parallel) | 6.008 | 1.162 |
| PyKeOps | 6.012 | 5.425 |
| SciPy (cdist) | 1.214 | 0.004 |
| NumPy | 7.800 | 0.008 |
| PyTorch (cdist) | 75.996 | 0.090 |
| torch.compile | 20.986 | 0.999 |
| PyTorch (blocked GEMM) | 77.001 | 0.075 |
| torch.compile (blocked GEMM) | 20.982 | 0.146 |
| JAX jit (blocked GEMM) | 0.713 | 0.052 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,183.699 | 0.000 | 1,183.699 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 93.311 | 0.000 | 93.311 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 343.702 | 0.000 | 343.702 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 87.722 | 0.000 | 87.722 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 177.659 | 0.000 | 177.659 | 0 | 0 |

#### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.910 | 0.265 |
| Parakeet (comprehension) | 0.912 | 0.002 |
| Parakeet (parallel primitives) | 0.906 | 0.001 |
| Parakeet (mapped kernel) | 0.963 | 0.002 |
| Parakeet (for loop) | 0.909 | 0.002 |
| Numba (parallel) | 12.733 | 0.010 |
| Faiss (IndexFlatL2) | 8.998 | 0.009 |
| SciPy (cKDTree) | 9.851 | 0.010 |
| scikit-learn (brute) | 107.510 | 0.110 |
| PyKeOps | 2.498 | 5.383 |
| NumPy | 302.004 | 0.301 |
| PyTorch (cdist) | 85.977 | 0.054 |
| torch.compile | 38.989 | 0.891 |
| PyTorch (blocked GEMM) | 292.831 | 0.296 |
| torch.compile (blocked GEMM) | 119.997 | 0.957 |
| JAX jit (blocked GEMM) | 2.728 | 0.059 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 259.692 | 0.000 | 259.692 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

#### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.565 | 0.003 |
| Parakeet (nn helpers) | 1.562 | 0.004 |
| Parakeet (comprehension) | 1.784 | 0.003 |
| Parakeet (parallel primitives) | 1.559 | 0.002 |
| Parakeet (for loop) | 3.501 | 0.005 |
| Numba (parallel) | 14.020 | 0.011 |
| PyKeOps | 12.914 | 5.448 |
| SciPy (cdist) | 72.021 | 0.073 |
| NumPy | 327.547 | 0.325 |
| PyTorch (cdist) | 101.925 | 0.146 |
| torch.compile | 45.077 | 1.013 |
| PyTorch (blocked GEMM) | 333.967 | 0.329 |
| torch.compile (blocked GEMM) | 1.207 | 1.129 |
| JAX jit (blocked GEMM) | 4.200 | 0.065 |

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
| Parakeet (array expressions) | 0.416 | 0.310 |
| Parakeet (nn helpers) | 0.434 | 0.111 |
| Parakeet (parallel primitives) | 0.308 | 0.657 |
| Numba (parallel) | 1.931 | 0.950 |
| NumPy | 5.407 | 0.024 |
| PyTorch SDPA | 124.740 | 0.442 |
| torch.compile | 157.328 | 0.252 |
| JAX jit (causal SDPA) | 1.217 | 0.070 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 302.343 | 0.000 | 302.343 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 106.647 | 0.000 | 106.647 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 652.717 | 0.000 | 652.717 | 0 | 0 |

#### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.698 | 0.233 |
| Parakeet (nn helpers) | 0.696 | 0.081 |
| Parakeet (parallel primitives) | 0.691 | 0.230 |
| Numba (parallel) | 36.000 | 0.591 |
| NumPy | 8.481 | 0.014 |
| PyTorch (cross_entropy) | 13.281 | 0.036 |
| torch.compile | 20.996 | 1.048 |
| JAX jit (blocked logsumexp) | 1.974 | 0.074 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 228.264 | 0.000 | 228.264 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 76.890 | 0.000 | 76.890 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 226.192 | 0.000 | 226.192 | 0 | 0 |

#### GBDT histogram split

3 inputs · 262,144 each

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.051 | 0.178 |
| Parakeet (comprehension) | 0.049 | 0.169 |
| Parakeet (array expressions) | 0.057 | 0.174 |
| Parakeet (for loop) | 0.082 | 0.173 |
| Numba (parallel) | 17.996 | 1.314 |
| Numba (serial) | 0.283 | 0.299 |
| NumPy | 0.759 | 0.001 |
| PyTorch (scatter_add) | 0.633 | 0.001 |
| torch.compile | 0.633 | 0.882 |
| JAX jit (segment sum) | 0.437 | 0.055 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 174.486 | 0.000 | 174.486 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 166.052 | 0.000 | 166.052 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 170.216 | 0.000 | 170.216 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 169.537 | 0.000 | 169.537 | 0 | 0 |

<!-- end measurements -->

## Hardware and methodology {#hardware-methodology-and-raw-data}

Both Google Cloud runs use matched inputs. The CPU uses one thread per
physical core. CUDA calls synchronize before timing ends. The suite normally
times five calls and caps repeats for calls over two seconds. It skips some
very slow comparators. A second pass uses `PARAKEET_BLAS=0`.

[Comparison setup](https://github.com/iskandr/parakeet/blob/v2.7.0/benchmarks/README.md#reproducing-the-a100-comparisons) · [Release source](https://github.com/iskandr/parakeet/tree/v2.7.0/benchmarks) · [Earlier results](benchmarks-archive.md)

<!-- hardware records -->

Measured commit [`03d70bdad37b`](https://github.com/iskandr/parakeet/commit/03d70bdad37b78adea3247476f41cbef202e8cea).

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
