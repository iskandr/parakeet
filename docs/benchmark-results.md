# Full benchmark results

Parakeet v2.5.0 was measured on an NVIDIA A100 and a 32-core CPU.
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

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/algebraic_gallery.py#L44) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 8.713 | 111.046 | 1.642 | 1.407 |
| Parakeet (comprehension) | 9.979 | 114.361 | 0.164 | 0.396 |
| Parakeet (parallel primitives) | 9.931 | 112.666 | 0.615 | 0.409 |
| Parakeet (mapped kernel) | 9.928 | 114.922 | 0.151 | 0.394 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.334 | 346.650 | 0.193 | 0.346 |
| torch.compile | 5.764 | 216.801 | 9.147 | 15.994 |
| PyTorch (blocked GEMM) | 14.494 | 4,965.501 | 0.015 | 4.693 |
| torch.compile (broadcast) | 18.557 | — | 4.510 | — |
| JAX jit | 32.802 | — | 4.906 | — |
| JAX jit (blocked GEMM) | 8.797 | 168.614 | 2.147 | 0.357 |
| Faiss (IndexFlatL2) | 4.834 | 84.369 | 0.078 | 0.182 |
| PyKeOps | 14.742 | 332.587 | 0.148 | 7.584 |
| Numba (parallel) | — | 489.519 | — | 1.894 |
| SciPy (cKDTree) | — | 1,020.334 | — | 1.025 |
| scikit-learn (brute) | — | 1,804.021 | — | 1.849 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 427.479 | — | 1.603 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,144.092 | 462.378 | 1,606.469 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 144.864 | 1.900 | 146.764 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.621 | 468.905 | 598.525 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 132.780 | 1.782 | 134.562 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,122.914 | 0.000 | 1,122.914 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 280.424 | 0.000 | 280.424 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 272.105 | 0.000 | 272.105 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 266.498 | 0.000 | 266.498 | 0 | 0 |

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
| Parakeet (NumPy style) · untiled | 7.575 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.667 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 7.649 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.736 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.262 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.750 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.531 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.823 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.174 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.155 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.900 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.045 | — | 3,168.0 | 16.0 |

<!-- end measurements -->

## Gaussian kernel regression {#gaussian-rbf-kernel-regression}

Average the training targets using distance-based weights. The CUDA
comprehension computes and normalizes the weights in one kernel.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/algebraic_gallery.py#L201) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.357 | 48.526 | 0.926 | 1.374 |
| Parakeet (nn helpers) | 12.364 | 49.011 | 0.155 | 0.148 |
| Parakeet (comprehension) | 12.379 | 122.862 | 0.851 | 0.465 |
| Parakeet (parallel primitives) | 11.555 | 48.949 | 0.149 | 0.144 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.462 | 436.904 | 0.033 | 0.459 |
| torch.compile | 3.838 | 182.917 | 4.716 | 1.345 |
| PyTorch (blocked GEMM) | 13.086 | 3,342.728 | 0.024 | 3.148 |
| torch.compile (broadcast) | 9.917 | — | 5.302 | — |
| JAX jit | 19.421 | — | 1.839 | — |
| JAX jit (blocked GEMM) | 6.163 | 265.577 | 2.587 | 0.363 |
| PyKeOps | 11.088 | 290.818 | 0.117 | 5.919 |
| Numba (parallel) | — | 330.417 | — | 1.504 |
| SciPy (cdist) | — | 4,867.839 | — | 5.065 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 332.608 | — | 1.692 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 131.075 | 776.516 | 907.591 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 135.320 | 1.422 | 136.742 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 128.816 | 703.921 | 832.737 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.666 | 1.396 | 131.061 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,308.844 | 0.000 | 1,308.844 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 94.403 | 0.000 | 94.403 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 340.480 | 0.000 | 340.480 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 89.825 | 0.000 | 89.825 | 0 | 0 |

<!-- end measurements -->

## Causal self-attention {#causal-self-attention}

Each token attends only to itself and earlier tokens. Both Parakeet
implementations use online softmax on CUDA.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/algebraic_gallery.py#L483) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

3 inputs · 8 × 16 × 2,048 × 64 each

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 5.044 | 70.762 | 0.275 | 0.399 |
| Parakeet (nn helpers) | 5.397 | 78.318 | 0.174 | 0.180 |
| Parakeet (parallel primitives) | 4.138 | 70.291 | 2.404 | 0.427 |
| CuPy | 33.402 | — | 1.123 | — |
| PyTorch SDPA | 3.380 | 8,573.626 | 0.013 | 8.968 |
| torch.compile | 3.453 | 8,424.224 | 0.135 | 8.247 |
| JAX jit | 6.616 | — | 2.496 | — |
| JAX jit (causal SDPA) | 6.626 | 600.821 | 0.685 | 0.508 |
| Numba (parallel) | — | 547.661 | — | 1.947 |
| NumPy | — | 3,770.770 | — | 4.173 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 156.506 | 105.727 | 262.234 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 157.511 | 3.880 | 161.390 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 238.741 | 2,153.364 | 2,392.105 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 313.338 | 0.000 | 313.338 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 105.464 | 0.000 | 105.464 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 352.461 | 0.000 | 352.461 | 0 | 0 |

<!-- end measurements -->

## Tree splits and training {#gbdt-histogram-split-and-decision-tree-training}

The split test bins gradients and Hessians and selects the best threshold.
The tree tests compare balanced and skewed data. Parakeet starts with host
arrays and returns the tree to the host. XGBoost starts with a prepared matrix.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/algebraic_gallery.py#L293) · [`cudatree_gbdt.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/cudatree_gbdt.py#L311) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/release_comparison.py#L611) · [`tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

3 inputs · 16M each

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.842 | 2.241 | 0.532 | 0.191 |
| Parakeet (comprehension) | 0.800 | 2.284 | 0.403 | 0.176 |
| Parakeet (array expressions) | 0.819 | 2.322 | 0.183 | 0.181 |
| Parakeet (for loop) | 0.838 | 2.285 | 0.287 | 0.181 |
| CuPy | 6.740 | — | 1.135 | — |
| PyTorch (scatter_add) | 10.695 | 37.217 | 0.066 | 0.038 |
| torch.compile | 5.383 | 37.461 | 0.836 | 0.959 |
| JAX jit | 6.870 | — | 0.494 | — |
| JAX jit (segment sum) | 8.696 | 43.900 | 0.504 | 0.097 |
| Numba (parallel) | — | 5.435 | — | 1.369 |
| Numba (serial) | — | 20.534 | — | 0.330 |
| NumPy | — | 58.678 | — | 0.059 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 181.306 | 341.704 | 523.009 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 174.004 | 221.329 | 395.333 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 173.105 | 1.609 | 174.714 | 4 | 0 |
    | Parakeet (for loop) | A100 | 169.278 | 109.903 | 279.181 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 183.901 | 0.000 | 183.901 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 170.562 | 0.000 | 170.562 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 174.909 | 0.000 | 174.909 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 174.910 | 0.000 | 174.910 | 0 | 0 |

### Single-tree training on balanced data

250k rows × 32 features, depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 631.468 | 36.302 | 3.652 | 1.625 |
| Parakeet (BFS->DFS) | 631.723 | 36.248 | 2.843 | 0.947 |
| XGBoost (CUDA hist, 1 tree) | 7.999 | — | 0.054 | — |
| CatBoost (CUDA, 1 tree) | 1,217.757 | — | 0.358 | — |
| CatBoost (CPU, 1 tree) | — | 141.427 | — | 0.206 |
| scikit-learn (HistGB) | — | 383.971 | — | 0.444 |
| LightGBM (1 tree) | — | 8.661 | — | 0.865 |
| XGBoost (hist, 1 tree) | — | 3.164 | — | 0.373 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,134.236 | 188.642 | 2,322.878 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,420.026 | 362.465 | 1,782.491 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,442.819 | 0.000 | 1,442.819 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 902.099 | 0.000 | 902.099 | 0 | 0 |

### Single-tree training on skewed data

250k rows × 32 features, depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 355.706 | 21.631 | 0.417 | 0.023 |
| Parakeet (BFS->DFS) | 354.368 | 16.619 | 0.374 | 0.022 |
| XGBoost (CUDA hist, 1 tree) | 8.963 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,211.016 | — | 0.302 | — |
| CatBoost (CPU, 1 tree) | — | 134.677 | — | 0.149 |
| scikit-learn (HistGB) | — | 379.112 | — | 0.394 |
| LightGBM (1 tree) | — | 18.737 | — | 0.147 |
| XGBoost (hist, 1 tree) | — | 2.462 | — | 0.034 |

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

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/algebraic_gallery.py#L617) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.027 | 137.089 | 2.625 | 0.344 |
| Parakeet (nn helpers) | 15.983 | 136.717 | 0.135 | 0.219 |
| Parakeet (parallel primitives) | 15.399 | 136.193 | 0.622 | 0.382 |
| CuPy | 19.301 | — | 0.930 | — |
| PyTorch (cross_entropy) | 6.018 | 227.269 | 0.007 | 0.307 |
| torch.compile | 3.236 | 151.666 | 2.097 | 1.347 |
| JAX jit | 4.436 | — | 2.327 | — |
| JAX jit (blocked logsumexp) | 7.658 | 136.519 | 2.160 | 0.216 |
| Numba (parallel) | — | 1,066.013 | — | 1.631 |
| NumPy | — | 895.598 | — | 0.876 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,152.325 | 450.431 | 2,602.756 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 112.071 | 1.341 | 113.412 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 147.978 | 452.242 | 600.221 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 202.287 | 0.000 | 202.287 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 79.454 | 0.000 | 79.454 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 232.151 | 0.000 | 232.151 | 0 | 0 |

<!-- end measurements -->

## nanoGPT training {#end-to-end-nanogpt-training-nvidia-a100}

One step includes the forward pass, backpropagation and an Adam update.
The first gradients and updates are checked against eager PyTorch FP32.
Launch counts include generated and vendor kernels.

[`nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/nanogpt.py#L47) · [Parakeet training](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/nanogpt_bench.py#L352) · [PyTorch and JAX](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT · 2 layers (batch 16, 64 tokens, width 128)

![nanoGPT · 2 layers (batch 16, 64 tokens, width 128)](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.388 | 14.578 | 0.527 | 0.371 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.496 | 7.605 | 8.802 | 3.600 | 7.2e-08 | 9.2e-08 | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 2.839 | 7.251 | 6.314 | 2.194 | 5.8e-08 | 7.6e-08 | 166 |
| Parakeet NumPy functional TF32 | 2.802 | Not run on this backend | 5.784 | — | 7.6e-05 | — | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 2.997 | Not run on this backend | 5.884 | — | 7.7e-05 | — | 166 |
| torch.compile FP32 | 4.955 | 8.615 | 16.721 | 20.484 | 6.1e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.822 | — | 6.196 | — | 7.2e-05 | — | — |
| torch.compile SDPA TF32 | 4.583 | — | 10.619 | — | 7.1e-05 | — | — |
| JAX jit FP32 | 2.393 | 16.720 | 57.918 | 0.561 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.886 | — | 18.637 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,589.191 | 2,824.963 | 8,414.154 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 3,320.349 | 2,793.707 | 6,114.055 | 17 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,868.431 | 2,688.312 | 5,556.743 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 2,989.116 | 2,694.597 | 5,683.713 | 21 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,545.819 | 0.000 | 3,545.819 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,136.365 | 0.000 | 2,136.365 | 0 | 0 |

### nanoGPT · 4 layers (batch 32, 128 tokens, width 256)

![nanoGPT · 4 layers (batch 32, 128 tokens, width 256)](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.847 | 69.468 | 0.040 | 0.099 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 13.019 | 74.652 | 5.124 | 2.921 | 1.5e-07 | 1.7e-07 | 285 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 12.563 | 66.240 | 4.756 | 2.842 | 1.6e-07 | 2e-07 | 294 |
| Parakeet NumPy functional TF32 | 5.936 | Not run on this backend | 4.817 | — | 7.8e-05 | — | 293 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 6.234 | Not run on this backend | 4.487 | — | 7.8e-05 | — | 302 |
| torch.compile FP32 | 8.565 | 51.831 | 12.981 | 8.535 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.157 | — | 10.121 | — | 7.7e-05 (1 outlier leaf) | — | — |
| torch.compile SDPA TF32 | 7.346 | — | 10.626 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.690 | 119.781 | 88.132 | 0.821 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.858 | — | 27.703 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,492.905 | 255.706 | 4,748.611 | 36 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 4,353.540 | 62.918 | 4,416.458 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,694.928 | 776.393 | 4,471.321 | 37 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,566.754 | 590.791 | 4,157.545 | 43 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,780.414 | 0.000 | 2,780.414 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,710.853 | 0.000 | 2,710.853 | 0 | 0 |

### nanoGPT · 6 layers (batch 32, 256 tokens, width 384)

![nanoGPT · 6 layers (batch 32, 256 tokens, width 384)](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.252 | 426.285 | 0.070 | 0.626 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.255 | 375.534 | 6.307 | 3.788 | 1.7e-07 | 1.5e-07 | 395 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 47.497 | 331.301 | 5.967 | 3.669 | 1.9e-07 | 1.4e-07 | 408 |
| Parakeet NumPy functional TF32 | 19.985 | Not run on this backend | 5.997 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 20.393 | Not run on this backend | 5.004 | — | 8.2e-05 (6 outlier leaves) | — | 426 |
| torch.compile FP32 | 45.681 | 256.825 | 17.735 | 10.743 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.957 | — | 15.718 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.274 | — | 12.525 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 46.185 | 504.764 | 83.340 | 1.453 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.643 | — | 29.541 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,557.330 | 65.101 | 5,622.430 | 39 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 5,374.724 | 65.003 | 5,439.727 | 39 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,539.449 | 930.340 | 5,469.788 | 41 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,638.667 | 898.360 | 4,537.027 | 44 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,280.677 | 0.000 | 3,280.677 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 3,206.983 | 0.000 | 3,206.983 | 0 | 0 |

<!-- end measurements -->

### CUDA compilers {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

Release runs use NVRTC. To compare NVRTC, NVCC and direct PTX, run
`python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

[`kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/parakeet/backends/kernel_emit_ptx.py) · [`cuda.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/parakeet/backends/cuda.py#L1128) · [`nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/nanogpt_bench.py#L848)

## PyTorch across compilers {#22-one-pytorch-function-across-compilers}

Run the same PyTorch functions through each compiler. The nanoGPT case
checks loss and gradients against eager PyTorch. The [training benchmark](#end-to-end-nanogpt-training-nvidia-a100)
also times the optimizer update.

[`torch_interop.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/torch_interop.py)

<!-- measurements torch_interop -->

### float16 dense product (1,280 × 1,280 × 1,280)

![float16 dense product (1,280 × 1,280 × 1,280)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.346 | 3.087 | 0.290 | 0.140 |
| PyTorch matmul | 0.057 | 2,088.032 | 0.158 | 2.132 |
| torch.compile | 0.114 | 2,085.804 | 0.137 | 2.261 |
| JAX (jit) | 0.137 | 3.146 | 1.287 | 0.033 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 87.351 | 0.112 | 87.463 | 0 | 0 |
    | Parakeet | 32-core CPU | 131.892 | 0.000 | 131.892 | 0 | 0 |

### float16 batched product (64 × 128 × 256 × 128)

![float16 batched product (64 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.328 | 0.528 | 0.102 | 0.113 |
| PyTorch matmul | 0.094 | 225.166 | 0.000 | 0.222 |
| torch.compile | 0.106 | 226.169 | 0.165 | 0.350 |
| JAX (jit) | 0.095 | 1.501 | 1.165 | 0.033 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 91.279 | 0.112 | 91.391 | 0 | 0 |
    | Parakeet | 32-core CPU | 109.335 | 0.000 | 109.335 | 0 | 0 |

### bfloat16 dense product (2,048 × 2,048 × 2,048)

![bfloat16 dense product (2,048 × 2,048 × 2,048)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.355 | 8.240 | 0.171 | 0.123 |
| PyTorch matmul | 0.167 | 19.905 | 0.133 | 0.027 |
| torch.compile | 0.221 | 19.499 | 0.131 | 0.103 |
| JAX (jit) | 0.282 | 6.396 | 1.339 | 0.029 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.264 | 0.102 | 21.366 | 0 | 0 |
    | Parakeet | 32-core CPU | 106.297 | 0.000 | 106.297 | 0 | 0 |

### bfloat16 batched product (64 × 256 × 256 × 256)

![bfloat16 batched product (64 × 256 × 256 × 256)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.352 | 1.681 | 0.035 | 0.116 |
| PyTorch matmul | 0.099 | 2.169 | 0.000 | 0.004 |
| torch.compile | 0.113 | 2.188 | 0.155 | 0.108 |
| JAX (jit) | 0.170 | 1.688 | 1.243 | 0.025 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 26.196 | 0.121 | 26.316 | 0 | 0 |
    | Parakeet | 32-core CPU | 111.540 | 0.000 | 111.540 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.638 | 3.248 | 0.003 | 0.274 |
| PyTorch eager | 0.507 | 6.077 | 0.001 | 0.003 |
| torch.compile | 0.449 | 1.479 | 1.357 | 1.747 |
| JAX (jit value_and_grad) | 0.227 | 3.082 | 0.202 | 0.072 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (compiled VJP) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (compiled VJP) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.887 | 16.046 | 7.761 | 3.416 |
| PyTorch eager | 7.190 | 11.098 | 0.008 | 0.028 |
| torch.compile | 2.899 | 5.270 | 5.465 | 4.896 |
| JAX (jit value_and_grad) | 1.222 | 20.684 | 60.930 | 0.737 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 885.981 | 885.981 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)

![PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 2.226 | 11.819 | 2.617 | 1.390 |
| PyTorch eager | 1.385 | 10.846 | 0.091 | 0.011 |
| torch.compile | 1.381 | 10.569 | 4.127 | 3.244 |
| JAX (jit) | 1.527 | 9.418 | 8.318 | 0.046 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 1,989.290 | 487.227 | 2,476.517 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,228.498 | 0.000 | 1,228.498 | 0 | 0 |

<!-- end measurements -->

## Bilateral filtering {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Smooth each pixel using weights based on distance and intensity.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/diverse_algorithms.py#L139) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 5.061 | 67.838 | 1.399 | 1.655 |
| Parakeet (2D comprehension) | 5.277 | 69.198 | 0.373 | 0.278 |
| PyTorch (CUDA eager) | 98.868 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.468 | — | 3.674 | — |
| JAX (CUDA jit) | 13.220 | — | 11.953 | — |
| Numba (parallel) | — | 291.071 | — | 1.168 |
| PyTorch (shifted stencil) | — | 4,764.078 | — | 4.461 |
| PyTorch (torch.compile) | — | 1,492.412 | — | 16.401 |
| JAX (jit shifted stencil) | — | 1,048.778 | — | 1.348 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,196.680 | 170.494 | 1,367.174 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 202.162 | 160.580 | 362.742 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,583.631 | 0.000 | 1,583.631 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 205.884 | 0.000 | 205.884 | 0 | 0 |

<!-- end measurements -->

## Sinkhorn optimal transport {#sinkhorn-optimal-transport}

Compare storing a cost matrix with recomputing distances at each iteration.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/diverse_algorithms.py#L221) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.456 | 17.768 | 2.245 | 0.488 |
| Parakeet (streaming O(N) memory) | 40.196 | 84.451 | 0.660 | 0.600 |
| PyTorch (CUDA eager) | 16.356 | — | 0.223 | — |
| PyTorch (CUDA torch.compile) | 3.319 | — | 0.688 | — |
| JAX (CUDA jit) | 5.119 | — | 0.419 | — |
| Numba (parallel online) | — | 305.544 | — | 1.690 |
| PyTorch (cdist + logsumexp) | — | 146.489 | — | 0.177 |
| PyTorch (torch.compile) | — | 62.346 | — | 1.098 |
| JAX (jit + logsumexp) | — | 117.831 | — | 0.252 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,342.991 | 878.608 | 2,221.599 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 327.420 | 273.979 | 601.400 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 464.324 | 0.000 | 464.324 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 510.427 | 0.000 | 510.427 | 0 | 0 |

<!-- end measurements -->

## Lorenz trajectories {#lorenz-63-rk4-chaotic-ode-ensemble}

Integrate independent trajectories with fourth-order Runge–Kutta.
Each trajectory keeps its own state through the time loop.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/diverse_algorithms.py#L548) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1M × 500)

![Batched RK4 Lorenz ODE (1M × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.267 | 62.104 | 0.207 | 0.220 |
| Parakeet (array expressions) | 5.328 | 63.478 | 0.360 | 0.316 |
| PyTorch (CUDA eager) | 447.852 | — | 0.461 | — |
| PyTorch (CUDA torch.compile) | 21.018 | — | 1.252 | — |
| JAX (CUDA jit) | 10.940 | — | 0.245 | — |
| Numba (parallel) | — | 366.268 | — | 0.814 |
| PyTorch (vectorized RK4) | — | 4,018.608 | — | 4.179 |
| PyTorch (torch.compile) | — | 55.088 | — | 1.583 |
| JAX (jit + fori_loop) | — | 1,018.222 | — | 1.108 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 105.673 | 90.967 | 196.640 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 187.659 | 160.421 | 348.080 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 154.832 | 0.000 | 154.832 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 248.137 | 0.000 | 248.137 | 0 | 0 |

<!-- end measurements -->

## Logistic regression {#l2-regularized-logistic-regression}

Gradient descent runs 50 full-batch steps with L2 regularization.
Scikit-learn runs L-BFGS to convergence.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/diverse_algorithms.py#L372) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100k × 128, 50 steps)

![L2 Logistic Regression (100k × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 8.961 | 50.938 | 0.980 | 0.308 |
| Parakeet (autodiff) | 31.486 | 53.878 | 0.616 | 1.182 |
| Parakeet (closed-form grad) | 27.470 | 51.490 | 0.453 | 0.335 |
| PyTorch (CUDA autograd) | 39.404 | — | 0.097 | — |
| PyTorch (CUDA torch.compile) | 13.215 | — | 3.359 | — |
| JAX (CUDA jit + value_and_grad) | 8.607 | — | 1.060 | — |
| NumPy (vectorized GD) | — | 208.974 | — | 0.236 |
| Numba (parallel) | — | 36.259 | — | 1.105 |
| PyTorch (autograd GD) | — | 82.508 | — | 0.087 |
| PyTorch (torch.compile) | — | 49.975 | — | 1.590 |
| JAX (jit + value_and_grad) | — | 501.566 | — | 0.602 |
| scikit-learn (L-BFGS solver) | — | 138.018 | — | 0.112 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 558.721 | 386.102 | 944.823 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 283.742 | 287.982 | 571.724 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 231.394 | 182.863 | 414.256 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 253.480 | 0.000 | 253.480 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,127.307 | 0.000 | 1,127.307 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 279.875 | 0.000 | 279.875 | 0 | 0 |

<!-- end measurements -->

## Graphs and sequences {#sparse-graph-and-sequence-dynamic-programming}

Rank graph nodes, align time series and decode hidden states.
The Viterbi check covers both the final scores and the full state sequence.

[PageRank](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/diverse_algorithms.py#L61) · [Sequence alignment](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/diverse_algorithms.py#L422) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/diverse_suite.py#L200) · [`graph_sequence_gpu.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100k nodes, 2M edges)

![Sparse graph PageRank (100k nodes, 2M edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.806 | 6.647 | 0.352 | 1.211 |
| Parakeet (comprehension) | 4.088 | 7.434 | 0.336 | 0.158 |
| JAX (sorted segment sum) | 7.927 | — | 0.218 | — |
| CuPy (CSR SpMV) | 6.612 | — | 9.733 | — |
| PyTorch (CUDA sparse CSR mm) | 3.377 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 58.395 | — | 0.063 |
| Numba (parallel) | — | 20.918 | — | 1.302 |
| PyTorch (sparse CSR mm) | — | 9.233 | — | 0.021 |
| JAX (jit segment_sum) | — | 95.879 | — | 0.147 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 231.368 | 105.667 | 337.035 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 221.495 | 98.340 | 319.835 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,034.936 | 0.000 | 1,034.936 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 146.906 | 0.000 | 146.906 | 0 | 0 |

### Batched Dynamic Time Warping (1k × 128)

![Batched Dynamic Time Warping (1k × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.648 | 1.731 | 0.386 | 0.182 |
| Parakeet (comprehension) | 0.624 | 1.828 | 0.399 | 0.151 |
| JAX (batched anti-diagonals) | 4.576 | 98.917 | 0.145 | 0.178 |
| PyTorch (CUDA anti-diagonals) | 81.378 | — | 0.129 | — |
| PyTorch (CUDA torch.compile) | 10.286 | — | 1.822 | — |
| Numba (parallel) | — | 1.720 | — | 0.738 |
| NumPy (anti-diagonal batched) | — | 547.695 | — | 0.582 |
| PyTorch (anti-diagonal batched) | — | 142.398 | — | 0.143 |
| PyTorch (torch.compile) | — | 13.659 | — | 2.510 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 197.192 | 180.964 | 378.156 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 202.438 | 189.549 | 391.987 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 177.826 | 0.000 | 177.826 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 146.492 | 0.000 | 146.492 | 0 | 0 |

### Batched HMM Viterbi (8k × 128 × 16)

![Batched HMM Viterbi (8k × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 4.013 | 1.982 | 0.482 | 0.219 |
| Parakeet (comprehension) | 4.034 | 2.009 | 0.536 | 0.223 |
| JAX (jit + lax.scan) | 4.396 | 103.335 | 0.346 | 0.189 |
| PyTorch (CUDA batched vectorized) | 15.765 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.742 | — | 1.302 | — |
| NumPy (batched vectorized) | — | 2,205.177 | — | 2.207 |
| Numba (parallel) | — | 6.553 | — | 1.088 |
| PyTorch (batched vectorized) | — | 112.652 | — | 0.111 |
| PyTorch (torch.compile) | — | 78.259 | — | 0.875 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 223.136 | 247.303 | 470.439 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 238.087 | 285.570 | 523.657 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 209.600 | 0.000 | 209.600 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 217.772 | 0.000 | 217.772 | 0 | 0 |

<!-- end measurements -->

## Scientific computing {#scientific-computing-numba-benchmark-suite-32-core-cpu}

These six kernels cover pricing, fractals, particle forces, diffusion, smoothing and clustering.

[Kernels](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/scientific_suite.py#L56) · [Comparisons](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/scientific_suite.py#L473)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20M float64)

![Black-Scholes Option Pricing (20M float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.949 | 47.606 | 2.365 | 1.791 |
| Parakeet (comprehension) | 0.940 | 53.162 | 0.191 | 0.181 |
| Parakeet (elementwise map) | 0.941 | 48.643 | 0.192 | 0.170 |
| PyTorch (eager) | 7.526 | 665.726 | 0.082 | 0.705 |
| PyTorch (torch.compile) | 1.004 | 24.857 | 3.366 | 2.555 |
| JAX (jit) | 1.168 | 47.671 | 0.218 | 0.116 |
| NumPy (broadcast) | — | 1,888.385 | — | 1.938 |
| Numba (parallel) | — | 50.658 | — | 0.859 |
| Numba (1T) | — | 909.767 | — | 1.117 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,222.902 | 109.402 | 2,332.304 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 87.513 | 97.022 | 184.535 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 88.849 | 97.445 | 186.295 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,592.403 | 0.000 | 1,592.403 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 134.375 | 0.000 | 134.375 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 129.099 | 0.000 | 129.099 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.248 | 54.513 | 0.174 | 0.056 |
| Parakeet (comprehension) | 1.390 | 54.495 | 0.225 | 0.153 |
| PyTorch (eager) | 345.126 | 17,315.037 | 0.378 | 17.710 |
| PyTorch (torch.compile) | 58.995 | 5,052.482 | 0.747 | 5.719 |
| JAX (jit) | 61.880 | 1,786.812 | 0.155 | 1.835 |
| NumPy (vectorized) | — | 30,729.404 | — | 30.876 |
| Numba (parallel) | — | 130.427 | — | 0.607 |
| Numba (1T) | — | 1,659.255 | — | 1.829 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 83.902 | 84.477 | 168.379 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 134.907 | 83.367 | 218.274 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 94.831 | 0.000 | 94.831 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.376 | 2.204 | 0.362 | 0.004 |
| Parakeet (array expressions) | 0.388 | 5.500 | 0.358 | 0.139 |
| Parakeet (comprehension) | 0.441 | 5.947 | 0.359 | 0.149 |
| PyTorch (eager) | 16.927 | 2,562.378 | 0.033 | 2.547 |
| PyTorch (torch.compile) | 2.151 | 82.871 | 7.599 | 3.887 |
| JAX (jit) | 2.107 | 4,135.697 | 0.242 | 4.159 |
| NumPy (broadcast) | — | 7,631.944 | — | 7.669 |
| Numba (parallel) | — | 16.284 | — | 0.447 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 137.849 | 217.242 | 355.091 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 139.381 | 212.732 | 352.113 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 158.128 | 194.452 | 352.579 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 130.408 | 0.000 | 130.408 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 140.374 | 0.000 | 140.374 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.978 | 2.771 | 0.364 | 0.213 |
| Parakeet (per-cell loop) | 2.124 | 2.885 | 0.317 | 0.194 |
| Parakeet (comprehension) | 2.165 | 7.874 | 0.329 | 0.199 |
| PyTorch (eager) | 8.257 | 281.250 | 0.009 | 0.281 |
| PyTorch (torch.compile) | 1.644 | 5.548 | 0.704 | 0.809 |
| JAX (jit) | 8.986 | 452.500 | 0.097 | 0.491 |
| NumPy (slicing) | — | 581.269 | — | 0.624 |
| Numba (parallel) | — | 6.997 | — | 0.504 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 162.558 | 192.837 | 355.396 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 156.212 | 153.146 | 309.357 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 162.212 | 158.556 | 320.769 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 203.744 | 0.000 | 203.744 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 188.322 | 0.000 | 188.322 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 192.870 | 0.000 | 192.870 | 0 | 0 |

### Exponential Moving Average Scan (40M float32)

![Exponential Moving Average Scan (40M float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.181 | 18.053 | 0.300 | 0.009 |
| Parakeet (SciPy lfilter) | 2.180 | 20.061 | 0.315 | 0.138 |
| PyTorch (parallel scan) | 2.104 | 51.767 | 0.081 | 0.043 |
| PyTorch (torch.compile) | 1.704 | 21.423 | 1.567 | 1.507 |
| JAX (associative_scan) | 3.784 | 98.118 | 1.785 | 0.333 |
| SciPy (lfilter) | — | 222.910 | — | 0.223 |
| Numba (1T) | — | 152.770 | — | 0.274 |
| Numba (parallel) | — | 106.099 | — | 1.381 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 93.315 | 199.216 | 292.531 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 105.851 | 202.048 | 307.898 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 118.598 | 0.000 | 118.598 | 0 | 0 |

### K-Means Lloyd Step (1M × 32, K = 64)

![K-Means Lloyd Step (1M × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.886 | 26.714 | 0.696 | 0.292 |
| Parakeet (comprehension) | 2.876 | 26.472 | 0.784 | 0.285 |
| PyTorch (cdist + scatter) | 4.917 | 219.973 | 0.029 | 0.163 |
| PyTorch (torch.compile) | 2.062 | 142.359 | 1.983 | 1.835 |
| JAX (jit) | 4.968 | 49.283 | 0.650 | 0.100 |
| NumPy (matmul + add.at) | — | 693.437 | — | 0.699 |
| Numba (parallel) | — | 51.007 | — | 2.365 |
| scikit-learn (KMeans, 1 iter) | — | 170.749 | — | 0.192 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 320.152 | 362.392 | 682.544 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 317.616 | 453.967 | 771.582 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 263.599 | 0.000 | 263.599 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 254.839 | 0.000 | 254.839 | 0 | 0 |

<!-- end measurements -->

## Planning matrix and graph operations {#17-distributive-index-network-planning}

Compare automatic planning, unplanned execution and hand-factored JAX.
The graph tasks test reachability and minimum bottleneck cost over two edges.
The projected moments compare direct PTX with NVRTC.

[`index_networks.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/index_networks.py)

<!-- measurements index_networks -->

### Four matrix factors and one vector (width 4,096)

![Four matrix factors and one vector (width 4,096)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.333 | 2.873 | 2.298 | 1.735 |
| Parakeet (source order) | 0.334 | 2.684 | 0.182 | 0.079 |
| JAX jit (factored) | 0.391 | 5.803 | 0.666 | 0.055 |
| PyTorch (factored) | 0.254 | 2.392 | 0.001 | 0.004 |
| PyTorch (torch.compile) | 0.247 | 2.675 | 2.729 | 2.266 |
| Numba (factored) | — | 2.442 | — | 0.618 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,957.691 | 311.833 | 2,269.524 | 0 | 0 |
    | Parakeet (source order) | A100 | 172.004 | 0.938 | 172.942 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,574.365 | 0.000 | 1,574.365 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 72.640 | 0.000 | 72.640 | 0 | 0 |

### Boolean reachability (2,048 × 1,024 × 1,536)

![Boolean reachability (2,048 × 1,024 × 1,536)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.115 | 0.033 | 0.480 | 0.180 |
| Parakeet (source order) | 16.373 | 0.098 | 0.391 | 0.108 |
| JAX jit (factored) | 0.135 | 0.666 | 0.170 | 0.046 |
| PyTorch (factored) | 0.070 | 0.141 | 0.024 | 0.025 |
| PyTorch (torch.compile) | 0.069 | 0.306 | 0.600 | 0.905 |
| Numba (parallel) | — | 0.076 | — | 0.640 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 131.557 | 341.474 | 473.031 | 0 | 0 |
    | Parakeet (source order) | A100 | 105.456 | 263.590 | 369.046 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 176.773 | 0.000 | 176.773 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 105.007 | 0.000 | 105.007 | 0 | 0 |

### Minimum bottleneck cost (2,048 × 1,024 × 1,536)

![Minimum bottleneck cost (2,048 × 1,024 × 1,536)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.124 | 0.053 | 0.504 | 0.129 |
| Parakeet (source order) | 21.503 | 19.793 | 0.447 | 0.131 |
| JAX jit (factored) | 0.151 | 1.603 | 0.154 | 0.047 |
| PyTorch (factored) | 0.067 | 0.141 | 0.029 | 0.001 |
| PyTorch (torch.compile) | 0.070 | 0.051 | 0.406 | 0.774 |
| Numba (parallel) | — | 0.045 | — | 0.823 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 135.801 | 361.097 | 496.898 | 0 | 0 |
    | Parakeet (source order) | A100 | 107.689 | 312.285 | 419.974 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 125.301 | 0.000 | 125.301 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 107.445 | 0.000 | 107.445 | 0 | 0 |

### Shared input projections (32,768 rows, widths 512 / 385 / 256)

![Shared input projections (32,768 rows, widths 512 / 385 / 256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 2.304 | 14.327 | 0.322 | 0.099 |
| Parakeet (separate projections) | 2.318 | 13.444 | 0.177 | 0.091 |
| JAX jit (factored) | 2.686 | 47.154 | 7.221 | 0.094 |
| PyTorch (factored) | 2.278 | 24.866 | 0.005 | 0.015 |
| PyTorch (torch.compile) | 2.312 | 23.617 | 0.702 | 0.793 |
| Numba (factored) | — | 27.066 | — | 0.490 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 143.288 | 3.879 | 147.167 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 152.406 | 10.056 | 162.462 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 77.784 | 0.000 | 77.784 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 71.073 | 0.000 | 71.073 | 0 | 0 |

### Two projected moments (256 × 512 × 512)

![Two projected moments (256 × 512 × 512)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.642 | 7.162 | 0.156 | 0.139 |
| Parakeet (NVRTC) | 0.662 | Not run on this backend | 0.189 | — |
| JAX jit | 0.569 | 8.424 | 0.479 | 0.024 |
| PyTorch (eager) | 1.485 | 53.304 | 0.014 | 0.052 |
| PyTorch (torch.compile) | 0.423 | 15.467 | 0.639 | 0.820 |
| Numba (parallel) | — | 84.409 | — | 0.707 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 94.088 | 56.983 | 151.071 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 93.583 | 89.921 | 183.505 | 0 | 0 |
    | Parakeet | 32-core CPU | 128.782 | 0.000 | 128.782 | 0 | 0 |

<!-- end measurements -->

## Nested pooling {#18-nested-csr-log-pooling-and-gradient}

Compute a pooled objective and the gradient of each packed score. NumPy supplies a float64 reference.

[`segmented_normalization.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/segmented_normalization.py)

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.629 | 1.300 | 1.464 | 1.212 |
| Parakeet (NumPy np.maximum.at + np.add.at) | 10.329 | 12.856 | 0.662 | 0.460 |
| JAX jit (sorted segment reductions) | 1.243 | 33.727 | 0.435 | 0.263 |
| PyTorch (scatter_reduce + autograd) | 1.677 | 213.890 | 0.137 | 0.047 |
| Numba (parallel) | — | 7.152 | — | 1.576 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,164.265 | 271.808 | 1,436.073 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | A100 | 321.780 | 319.893 | 641.673 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,071.607 | 0.000 | 1,071.607 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | 32-core CPU | 438.864 | 0.000 | 438.864 | 0 | 0 |

<!-- end measurements -->

## 3D wavefronts {#19-n-dimensional-causal-wavefronts}

Each cell depends on three earlier neighbors. A serial float64 calculation
checks the final value and its directional derivative.

[`wavefront_stencils.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/wavefront_stencils.py)

<!-- measurements wavefront_stencils -->

### 3D causal stencil value and directional derivative (96 × 128 × 128)

![3D causal stencil value and directional derivative (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 6.033 | 3.913 | 0.327 | 0.006 |
| Parakeet (nested loop) | 6.427 | 6.893 | 0.360 | 0.279 |
| JAX jit (rolling hyperplane JVP) | 4.968 | 53.997 | 0.157 | 0.153 |
| PyTorch (rolling hyperplane JVP) | 242.502 | 183.432 | 0.243 | 0.182 |
| Numba (parallel wavefront JVP) | — | 11.123 | — | 0.011 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 159.924 | 153.662 | 313.586 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 201.260 | 144.215 | 345.475 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 268.157 | 0.000 | 268.157 | 0 | 0 |

### 3D causal stencil (96 × 128 × 128)

![3D causal stencil (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.369 | 2.700 | 0.362 | 0.003 |
| Parakeet (nested loop) | 3.709 | 5.483 | 0.312 | 0.241 |
| JAX jit (rolling hyperplanes) | 5.736 | 16.527 | 0.169 | 0.126 |
| PyTorch (rolling hyperplanes) | 122.315 | 90.274 | 0.218 | 0.094 |
| Numba (parallel wavefront) | — | 5.623 | — | 1.123 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 137.675 | 196.686 | 334.361 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 171.460 | 128.952 | 300.412 | 0 | 0 |
    | Parakeet | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 233.132 | 0.000 | 233.132 | 0 | 0 |

<!-- end measurements -->

## Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

Native inputs include conversion. Prepacked inputs start as arrays.
Salmon includes startup and file I/O. Isovar starts with host reads and
returns results to the host. OpenVax starts with preconstructed reads.

[`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/bio_algorithms.py#L192) · [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/bio_gallery.py#L152) · [`bio_extended.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/bio_extended.py#L85) · [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/patro_longread_rna.py#L329) · [`isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/examples/isovar_assembly.py#L698) · [`bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/bio_head_to_head.py#L157) · [`isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (800 × 128 bp)

![Affine-gap Gotoh scores (800 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 10.243 | 1.223 | 0.500 | 0.263 |
| Parakeet (full traceback) | 52.236 | 2.414 | 0.796 | 0.395 |
| Parakeet (Biotite sequences to score) | 20.020 | 8.564 | 0.551 | 0.352 |
| CuPy RawKernel (Gotoh affine DP) | 5.012 | — | 0.103 | — |
| Biopython (C PairwiseAligner) | — | 52.688 | — | 0.054 |
| Biotite (Cython align_optimal) | — | 90.005 | — | 0.090 |
| parasail (C SIMD) | — | 39.524 | — | 0.039 |
| Numba (parallel) | — | 1.153 | — | 1.047 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 305.906 | 177.108 | 483.014 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 564.977 | 169.448 | 734.426 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 336.630 | 185.461 | 522.091 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 258.573 | 0.000 | 258.573 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 388.314 | 0.000 | 388.314 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 339.220 | 0.000 | 339.220 | 0 | 0 |

### Edit distance (4k × 256 bp)

![Edit distance (4k × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.723 | 0.791 | 0.563 | 1.780 |
| Parakeet (naive DP) | 25.461 | 10.351 | 0.334 | 0.153 |
| Parakeet (list[str] to result) | 3.789 | 2.404 | 0.612 | 0.254 |
| Parakeet (pandas Arrow strings to result) | 2.712 | 1.292 | 0.277 | 0.199 |
| CuPy RawKernel (Myers 64-bit) | 0.261 | — | 0.157 | — |
| edlib (C++ Myers) | — | 25.121 | — | 0.025 |
| rapidfuzz (C++ SIMD) | — | 19.551 | — | 0.020 |
| Numba (parallel) | — | 0.498 | — | 1.647 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 204.143 | 189.786 | 393.929 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 171.572 | 130.979 | 302.552 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 361.135 | 237.082 | 598.217 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 265.257 | 1.461 | 266.718 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 1,633.828 | 0.000 | 1,633.828 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 139.628 | 0.000 | 139.628 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 247.788 | 0.000 | 247.788 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 193.872 | 0.000 | 193.872 | 0 | 0 |

### 2,048-bit Tanimoto 1-NN (512 × 32,768)

![2,048-bit Tanimoto 1-NN (512 × 32,768)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.869 | 4.336 | 0.736 | 0.306 |
| Parakeet (NumPy bitwise_count) | 1.448 | 6.336 | 1.532 | 0.295 |
| PyTorch (float32) | 5.488 | 62.847 | 0.139 | 0.065 |
| PyTorch (torch.compile float32) | 4.985 | 36.368 | 3.478 | 2.442 |
| JAX (jit float32) | 1.077 | 69.181 | 2.074 | 0.139 |
| RDKit (C++ BulkTanimoto) | — | 2,275.320 | — | 2.272 |
| Numba (parallel) | — | 7.822 | — | 0.936 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 159.641 | 567.831 | 727.472 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 171.205 | 1,349.067 | 1,520.273 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 298.958 | 0.000 | 298.958 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 282.665 | 0.000 | 282.665 | 0 | 0 |

### Batched Kabsch 3D RMSD (16k × 128 CA)

![Batched Kabsch 3D RMSD (16k × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 2.143 | 2.063 | 3.064 | 1.731 |
| Parakeet (comprehension) | 3.800 | 2.312 | 3.315 | 0.706 |
| Parakeet (Biotite atoms to result) | 8.231 | 2.881 | 3.069 | 0.664 |
| PyTorch (batched SVD) | 11.169 | 144.228 | 0.890 | 0.099 |
| JAX (jit batched SVD) | 9.512 | 18.996 | 0.941 | 0.149 |
| NumPy (batched SVD) | — | 234.279 | — | 0.235 |
| Biotite (batched f32) | — | 221.112 | — | 0.221 |
| Numba (parallel) | — | 3.885 | — | 3.575 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 396.267 | 2,655.254 | 3,051.521 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 406.098 | 2,894.631 | 3,300.728 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 395.288 | 2,637.077 | 3,032.365 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,726.618 | 0.000 | 1,726.618 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 700.642 | 0.000 | 700.642 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 658.468 | 0.000 | 658.468 | 0 | 0 |

### 6-channel BAM pileup (8M reads)

![6-channel BAM pileup (8M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 1.174 | 15.678 | 0.378 | 0.175 |
| Parakeet (NumPy np.add.at) | 0.726 | 34.916 | 0.255 | 0.179 |
| PyTorch (scatter_add) | 0.907 | 76.275 | 0.007 | 0.079 |
| JAX (jit scatter) | 1.115 | 110.269 | 0.070 | 0.136 |
| NumPy (6× bincount) | — | 290.702 | — | 0.290 |
| Numba (1T) | — | 92.344 | — | 0.313 |
| Numba (parallel) | — | 24.253 | — | 1.895 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 172.047 | 197.265 | 369.312 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 118.501 | 130.406 | 248.907 | 1 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 150.543 | 0.000 | 150.543 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 138.969 | 0.000 | 138.969 | 0 | 0 |

### Backbone Ramachandran dihedrals (2k × 256)

![Backbone Ramachandran dihedrals (2k × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.168 | 2.568 | 0.316 | 0.159 |
| Parakeet (comprehension) | 0.170 | 3.336 | 0.443 | 0.186 |
| Parakeet (array expressions) | 0.973 | 2.771 | 1.211 | 1.185 |
| Parakeet (Biotite atoms to result) | 7.711 | 3.417 | 1.941 | 0.974 |
| PyTorch (vectorized) | 0.766 | 213.518 | 0.007 | 0.229 |
| PyTorch (torch.compile) | 0.257 | 1.665 | 1.941 | 1.667 |
| JAX (jit) | 0.767 | 18.900 | 0.371 | 0.106 |
| NumPy (broadcast) | — | 210.117 | — | 0.225 |
| Biotite (dihedral) | — | 178.909 | — | 0.185 |
| Numba (parallel) | — | 1.473 | — | 0.820 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 180.949 | 127.353 | 308.302 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 273.249 | 161.379 | 434.629 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 803.782 | 388.891 | 1,192.673 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,390.684 | 523.020 | 1,913.703 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 153.483 | 0.000 | 153.483 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 179.709 | 0.000 | 179.709 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,173.328 | 0.000 | 1,173.328 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 962.211 | 0.000 | 962.211 | 0 | 0 |

### C-alpha contact map (8,192 atoms, d < 8 Å)

![C-alpha contact map (8,192 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.476 | 0.856 | 1.476 | 0.330 |
| Parakeet (comprehension) | 3.330 | 2.732 | 0.326 | 0.115 |
| Parakeet (pair filter) | 3.210 | 5.173 | 0.436 | 0.109 |
| Parakeet (Biotite atoms to result) | 6.787 | 5.004 | 0.350 | 0.132 |
| PyTorch (cdist + nonzero) | 3.509 | 134.786 | 0.041 | 0.143 |
| JAX (jit pairwise + nonzero) | 24.165 | 896.034 | 1.266 | 0.934 |
| SciPy (cKDTree.query_pairs) | — | 10.026 | — | 0.012 |
| Biotite (CellList) | — | 28.753 | — | 0.033 |
| Numba (parallel O(N^2)) | — | 16.429 | — | 1.044 |
| SciPy (cdist full matrix) | — | 432.807 | — | 0.435 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 501.409 | 958.767 | 1,460.176 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 158.906 | 158.603 | 317.509 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 174.963 | 251.351 | 426.314 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 177.173 | 160.450 | 337.623 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 325.484 | 0.000 | 325.484 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 109.373 | 0.000 | 109.373 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 100.720 | 0.000 | 100.720 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 119.245 | 0.000 | 119.245 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 1.979 | 3.233 | 0.348 | 0.142 |
| Parakeet (read comprehension) | 2.989 | 3.938 | 0.503 | 0.164 |
| Parakeet (FASTQ text pairs to result) | 8.027 | 8.954 | 0.340 | 0.148 |
| CuPy RawKernel (rolling 21-mer) | 0.681 | — | 1.225 | — |
| Numba (parallel rolling) | — | 92.473 | — | 3.298 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 172.875 | 167.329 | 340.204 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 222.484 | 271.019 | 493.503 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 193.506 | 131.464 | 324.970 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 134.951 | 0.000 | 134.951 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 156.395 | 0.000 | 156.395 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 135.312 | 0.000 | 135.312 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.431 | 0.435 | 0.833 | 0.361 |
| Parakeet (list[str] to result) | 8.391 | 1.450 | 0.241 | 0.164 |
| CuPy RawKernel (unitig scoring) | 3.365 | — | 0.227 | — |
| Numba (same unitig scoring, parallel) | — | 11.999 | — | 0.010 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 468.085 | 341.491 | 809.576 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 100.749 | 124.771 | 225.520 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 354.044 | 0.000 | 354.044 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 159.049 | 0.000 | 159.049 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.377 | 3.410 | 0.838 | 0.410 |
| Parakeet (k-mer + EM) | 13.701 | 20.993 | 0.670 | 0.396 |
| Parakeet (list[str] to abundance) | 28.050 | 18.800 | 0.876 | 0.491 |
| CuPy RawKernel (rolling EC + EM) | 4.914 | — | 1.153 | — |
| Numba (parallel EC + EM) | — | 10.319 | — | 4.307 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 586.675 | 224.141 | 810.816 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 438.814 | 150.962 | 589.776 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 642.123 | 180.867 | 822.990 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 402.955 | 0.000 | 402.955 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 369.008 | 0.000 | 369.008 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 464.172 | 0.000 | 464.172 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)

![Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 30.001 | 1.184 | 3.442 | 1.963 |
| Parakeet (joint pipeline) | 25.821 | 1.343 | 1.630 | 1.373 |
| CuPy RawKernel (partition + assemble + translate) | 9.128 | — | 0.429 | — |
| Numba (parallel, 32T) | — | 42.000 | — | 10.127 |
| isovar (openvax Python) | — | 8,421.508 | — | 8.435 |
| Python (pure reference) | — | 1,872.598 | — | 1.873 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,175.707 | 819.125 | 2,994.832 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,033.364 | 537.739 | 1,571.103 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,810.030 | 0.000 | 1,810.030 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,361.640 | 0.000 | 1,361.640 | 0 | 0 |

<!-- end measurements -->

## Packed sequences {#21-sub-byte-sequence-indexing}

Gather two-bit codes from a byte buffer with a three-item offset. An unpacked reference checks every code.

[`packed_sequences.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/packed_sequences.py)

<!-- measurements packed_sequences -->

### 2-bit gather (≈16.78M indices from 33M symbols)

![2-bit gather (≈16.78M indices from 33M symbols)](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.356 | 2.436 | 1.175 | 0.973 |
| Parakeet (plain indexing) | 0.356 | 2.356 | 0.140 | 0.090 |
| Parakeet (comprehension) | 0.394 | 2.495 | 0.085 | 0.086 |
| JAX jit (packed gather) | 0.400 | 9.519 | 0.103 | 0.069 |
| PyTorch (packed gather) | 1.636 | 93.142 | 0.089 | 0.094 |
| PyTorch (torch.compile) | 0.281 | 2.826 | 3.178 | 2.140 |
| Numba (parallel) | — | 2.155 | — | 0.528 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,089.813 | 60.013 | 1,149.826 | 0 | 0 |
    | Parakeet (plain indexing) | A100 | 83.888 | 52.460 | 136.347 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 80.867 | 0.323 | 81.190 | 1 | 0 |
    | Parakeet | 32-core CPU | 822.170 | 0.000 | 822.170 | 0 | 0 |
    | Parakeet (plain indexing) | 32-core CPU | 85.108 | 0.000 | 85.108 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 80.493 | 0.000 | 80.493 | 0 | 0 |

<!-- end measurements -->

## Sparse products and alignment coverage {#24-sparse-products-and-alignment-coverage}

Normalize sparse rows and multiply by 64 feature columns, or count aligned
bases after filtering reads. Arrow timings include validation and transfer.

[`columnar_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/columnar_inputs.py)

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (131,072 rows × 64 features)

![Row-normalized sparse product (131,072 rows × 64 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 2.691 | 5.014 | 0.428 | 0.177 |
| Parakeet (CSR comprehension) | 13.631 | 17.791 | 0.551 | 0.179 |
| CuPy sparse | 6.213 | — | 0.898 | — |
| PyTorch (sparse CSR) | 1.247 | 8.839 | 0.081 | 0.032 |
| JAX (jit segment_sum) | 11.457 | 376.692 | 0.136 | 0.323 |
| SciPy sparse | — | 341.593 | — | 0.351 |
| Numba (parallel) | — | 4.229 | — | 1.164 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 260.468 | 157.366 | 417.834 | 0 | 0 |
    | Parakeet (CSR comprehension) | A100 | 284.742 | 243.885 | 528.628 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 167.611 | 0.000 | 167.611 | 0 | 0 |
    | Parakeet (CSR comprehension) | 32-core CPU | 156.205 | 0.000 | 156.205 | 0 | 0 |

### Aligned-base coverage (262,144 records × 524,288 positions)

![Aligned-base coverage (262,144 records × 524,288 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 1.944 | 5.333 | 0.403 | 0.207 |
| Parakeet (NumPy arrays) | 3.059 | 2.832 | 0.884 | 0.303 |
| CuPy | 4.153 | — | 1.841 | — |
| Parakeet (Arrow batch to result) | 27.165 | 20.416 | 0.033 | 0.028 |
| PyTorch (eager) | 1.187 | 6.505 | 0.115 | 0.010 |
| JAX (jit) | 0.394 | 13.238 | 0.387 | 0.178 |
| NumPy | — | 24.175 | — | 0.033 |
| Numba (parallel) | — | 14.145 | — | 1.409 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 170.117 | 223.164 | 393.281 | 1 | 0 |
    | Parakeet (NumPy arrays) | A100 | 463.516 | 401.452 | 864.969 | 0 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 196.546 | 0.000 | 196.546 | 0 | 0 |
    | Parakeet (NumPy arrays) | 32-core CPU | 293.867 | 0.000 | 293.867 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Molecular workloads {#26-periodic-atomistic-and-molecular-workloads}

Find periodic neighbors in an argon lattice, then differentiate energies
on a fixed neighbor list. Fingerprint search runs separately on resident
data and on SMILES strings.

[`atomistic_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (4,096 atoms)

![Periodic neighbors (4,096 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.219 | 7.151 | 2.235 | 1.432 |
| CuPy | 6.316 | — | 1.802 | — |
| PyTorch (eager) | 6.318 | 329.354 | 0.189 | 0.354 |
| JAX (jit) | 10.642 | 328.887 | 2.129 | 0.894 |
| NumPy | — | 1,135.521 | — | 1.137 |
| Numba (parallel) | — | 5.566 | — | 1.760 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,692.382 | 501.690 | 2,194.072 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,269.247 | 0.000 | 1,269.247 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.437 | 0.578 | 1.762 | 0.240 |
| Parakeet (NumPy + value_and_grad) | 0.442 | 0.587 | 0.227 | 0.243 |
| CuPy | 0.551 | — | 1.096 | — |
| PyTorch (autograd) | 1.125 | 2.736 | 0.117 | 0.038 |
| JAX (jit value_and_grad) | 0.175 | 1.675 | 0.226 | 0.149 |
| NumPy | — | 12.403 | — | 0.013 |
| Numba (parallel) | — | 0.077 | — | 1.445 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,393.158 | 360.286 | 1,753.444 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | A100 | 217.538 | 1.666 | 219.204 | 6 | 0 |
    | Parakeet | 32-core CPU | 233.465 | 0.000 | 233.465 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | 32-core CPU | 238.599 | 0.000 | 238.599 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.224 | 0.469 | 0.328 | 0.194 |
| Parakeet (NumPy np.add.at) | 0.227 | 0.435 | 0.280 | 0.176 |
| CuPy | 0.340 | — | 0.340 | — |
| PyTorch (eager) | 0.252 | 1.376 | 0.012 | 0.002 |
| PyTorch (torch.compile) | 0.081 | 11.977 | 4.031 | 2.350 |
| JAX (jit) | 0.118 | 1.370 | 0.091 | 0.049 |
| NumPy | — | 8.151 | — | 0.009 |
| Numba (parallel) | — | 0.067 | — | 0.650 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 170.544 | 149.394 | 319.938 | 2 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 152.453 | 120.151 | 272.604 | 3 | 0 |
    | Parakeet | 32-core CPU | 189.743 | 0.000 | 189.743 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 172.473 | 0.000 | 172.473 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.482 | 0.967 | 0.579 | 0.368 |
| Parakeet (NumPy np.add.at + value_and_grad) | 0.482 | 1.312 | 0.545 | 0.377 |
| CuPy | 0.972 | — | 0.002 | — |
| PyTorch (autograd) | 1.382 | 4.160 | 0.003 | 0.196 |
| JAX (jit value_and_grad) | 0.177 | 2.971 | 0.191 | 0.082 |
| NumPy | — | 23.488 | — | 0.026 |
| Numba (parallel) | — | 0.141 | — | 1.172 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 314.020 | 254.931 | 568.951 | 2 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | A100 | 291.019 | 243.463 | 534.482 | 6 | 0 |
    | Parakeet | 32-core CPU | 360.542 | 0.000 | 360.542 | 0 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | 32-core CPU | 371.756 | 0.000 | 371.756 | 0 | 0 |

### Graph message passing (8,192 mols × 64 features)

![Graph message passing (8,192 mols × 64 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.221 | 4.964 | 0.375 | 0.140 |
| Parakeet (NumPy np.add.at) | 0.327 | 2.006 | 0.245 | 0.139 |
| CuPy | 0.181 | — | 0.349 | — |
| PyTorch (eager) | 0.143 | 0.890 | 0.002 | 0.066 |
| PyTorch (torch.compile) | 0.127 | 0.981 | 0.722 | 0.752 |
| JAX (jit) | 0.235 | 2.974 | 1.682 | 0.057 |
| NumPy | — | 40.513 | — | 0.045 |
| Numba (parallel) | — | 93.898 | — | 2.732 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 141.718 | 137.381 | 279.099 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 129.188 | 108.050 | 237.238 | 1 | 0 |
    | Parakeet | 32-core CPU | 130.104 | 0.000 | 130.104 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 132.230 | 0.000 | 132.230 | 0 | 0 |

### Resident fingerprint query (65,536 molecules)

![Resident fingerprint query (65,536 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.110 | 0.121 | 0.200 | 0.095 |
| Parakeet (NumPy bitwise_count) | 0.111 | 0.043 | 0.204 | 0.093 |
| RDKit bulk (CPU) | 8.870 | 6.209 | 0.010 | 0.007 |
| PyTorch (LUT popcount) | 1.377 | 76.432 | 0.028 | 0.071 |
| PyTorch (torch.compile) | 0.108 | 2.890 | 0.886 | 0.994 |
| JAX (jit popcount) | 0.136 | 0.182 | 0.087 | 0.055 |
| Numba (parallel) | — | 5.996 | — | 0.546 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 90.856 | 104.195 | 195.051 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 90.629 | 109.068 | 199.697 | 0 | 0 |
    | Parakeet | 32-core CPU | 91.026 | 0.000 | 91.026 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 90.875 | 0.000 | 90.875 | 0 | 0 |

### SMILES to fingerprint similarities (1,024 molecules)

![SMILES to fingerprint similarities (1,024 molecules)](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.255 | 30.375 | 0.051 | 0.031 |
| RDKit parse and bulk (CPU) | 30.286 | 19.390 | 0.031 | 0.019 |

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

[`pandas.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/parakeet/pandas.py) · [`pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/pandas_suite.py#L288)

<!-- measurements pandas -->

### Salary statistics by department (5M rows, 64 groups)

![Salary statistics by department (5M rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.498 | 2.407 | 0.481 | 1.036 |
| Parakeet (pandas, dense keys) | 0.670 | 3.629 | 0.421 | 0.363 |
| Parakeet (SeriesGroupBy .agg) | 0.680 | 2.759 | 0.170 | 0.205 |
| Parakeet (pandas, dynamic keys) | 2.244 | 3.374 | 0.819 | 0.398 |
| Parakeet (direct pd.DataFrame) | 21.381 | 4.112 | 0.414 | 0.268 |
| cuDF (GPU) | 9.886 | — | 0.120 | — |
| pandas (eager) | — | 148.884 | — | 0.156 |
| Polars | — | 21.421 | — | 0.044 |
| DuckDB | — | 7.053 | — | 0.011 |
| Numba (parallel) | — | 17.980 | — | 1.972 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 203.985 | 250.451 | 454.436 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 157.248 | 255.405 | 412.654 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 160.605 | 1.615 | 162.220 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 366.816 | 434.262 | 801.079 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 370.893 | 5.389 | 376.282 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 889.130 | 0.000 | 889.130 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 355.406 | 0.000 | 355.406 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 196.291 | 0.000 | 196.291 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 387.520 | 0.000 | 387.520 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 258.107 | 0.000 | 258.107 | 0 | 0 |

### Multi-Key GroupBy (5M rows, 512 groups)

![Multi-Key GroupBy (5M rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.685 | 5.344 | 1.909 | 1.567 |
| Parakeet (direct pd.DataFrame) | 30.671 | 6.479 | 1.381 | 0.007 |
| cuDF (GPU) | 8.205 | — | 0.017 | — |
| pandas (eager) | — | 207.923 | — | 0.218 |
| Polars | — | 22.762 | — | 0.027 |
| DuckDB | — | 6.656 | — | 0.010 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,519.249 | 357.273 | 1,876.522 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,314.170 | 7.427 | 1,321.597 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,547.554 | 0.000 | 1,547.554 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Left Join + Sort + Top-50 (2M rows, string col)

![Left Join + Sort + Top-50 (2M rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.620 | 2.638 | 0.774 | 0.333 |
| Parakeet (direct pd.DataFrame) | 12.946 | 5.024 | 0.485 | 0.304 |
| cuDF (GPU) | 18.542 | — | 0.054 | — |
| pandas (eager) | — | 68.896 | — | 0.078 |
| Polars | — | 23.593 | — | 0.054 |
| DuckDB | — | 7.727 | — | 0.008 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 452.347 | 299.460 | 751.807 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 448.485 | 5.202 | 453.687 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 321.731 | 0.000 | 321.731 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 290.713 | 0.000 | 290.713 | 0 | 0 |

### merge_asof Backward Join (2M × 2M)

![merge_asof Backward Join (2M × 2M)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.329 | 4.739 | 0.194 | 0.138 |
| Parakeet (direct pd.DataFrame) | 22.474 | 5.014 | 0.153 | 0.005 |
| pandas (eager) | — | 43.258 | — | 0.050 |
| Polars | — | 22.026 | — | 0.030 |
| DuckDB | — | 37.983 | — | 0.065 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 104.155 | 83.362 | 187.517 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 103.868 | 0.505 | 104.373 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 128.206 | 0.000 | 128.206 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5M rows)

![Time-Series Rolling + EWM + Returns (5M rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.927 | 2.916 | 1.025 | 0.569 |
| Parakeet (direct pd.Series) | 35.115 | 3.308 | 0.680 | 0.547 |
| cuDF (GPU) | 9.975 | — | 0.076 | — |
| pandas (eager) | — | 219.479 | — | 0.214 |
| Polars | — | 101.966 | — | 0.144 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 560.116 | 450.049 | 1,010.165 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 559.742 | 4.507 | 564.249 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 556.818 | 0.000 | 556.818 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 537.353 | 0.000 | 537.353 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5M rows)

![EWM(span=19) Mean/Std + Expanding (5M rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.007 | 6.464 | 1.136 | 0.515 |
| Parakeet (direct pd.Series) | 44.050 | 6.616 | 0.731 | 0.502 |
| cuDF (GPU) | 18.635 | — | 4.437 | — |
| pandas (eager) | — | 349.828 | — | 0.358 |
| Polars | — | 67.988 | — | 0.082 |
| Numba (1T) | — | 83.217 | — | 0.457 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 569.867 | 544.605 | 1,114.471 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 574.172 | 6.016 | 580.187 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 490.188 | 0.000 | 490.188 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 480.021 | 0.000 | 480.021 | 0 | 0 |

### String .str Pipeline (1M rows, 4 ops)

![String .str Pipeline (1M rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.464 | 1.110 | 0.243 | 0.110 |
| Parakeet (direct pd.Series Arrow) | 10.770 | 1.367 | 0.148 | 0.094 |
| cuDF (GPU) | 2.427 | — | 0.008 | — |
| pandas (eager, object str) | — | 88.852 | — | 0.093 |
| pandas (eager, pyarrow str) | — | 92.050 | — | 0.099 |
| Polars | — | 103.281 | — | 0.113 |
| PyArrow (compute) | — | 83.739 | — | 0.087 |
| DuckDB | — | 84.466 | — | 0.085 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 120.447 | 115.446 | 235.893 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 129.268 | 0.824 | 130.092 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 105.844 | 0.000 | 105.844 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 89.468 | 0.000 | 89.468 | 0 | 0 |

### Clean + Clip + Between + Rank (2M rows, 10% nulls)

![Clean + Clip + Between + Rank (2M rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.719 | 9.275 | 0.579 | 0.181 |
| Parakeet (direct pd.Series Float64) | 19.853 | 13.826 | 0.253 | 0.145 |
| cuDF (GPU) | 8.698 | — | 0.020 | — |
| pandas (eager) | — | 329.093 | — | 0.329 |
| Polars | — | 77.824 | — | 0.099 |
| DuckDB | — | 118.350 | — | 0.164 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 203.015 | 364.995 | 568.010 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 205.805 | 2.472 | 208.277 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 157.148 | 0.000 | 157.148 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 124.778 | 0.000 | 124.778 | 0 | 0 |

### cut Binning + GroupBy (5M rows, 10 bins)

![cut Binning + GroupBy (5M rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.602 | 10.274 | 0.352 | 0.152 |
| Parakeet (direct pd.DataFrame) | 18.490 | 10.620 | 0.214 | 0.148 |
| cuDF (GPU) | 11.979 | — | 0.602 | — |
| pandas (eager) | — | 230.032 | — | 0.233 |
| Polars | — | 284.570 | — | 0.293 |
| DuckDB | — | 10.207 | — | 0.013 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 187.626 | 157.730 | 345.356 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 186.779 | 0.890 | 187.669 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 138.258 | 0.000 | 138.258 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 134.755 | 0.000 | 134.755 | 0 | 0 |

### Portfolio valuation (20M positions)

![Portfolio valuation (20M positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet ([`@par.record`](api.md#parakeet.record) class) | 0.480 | 4.487 | 0.189 | 0.136 |
| Parakeet (Python @dataclass) | 0.477 | 4.472 | 0.094 | 0.128 |
| PyTorch (eager) | 2.721 | 108.731 | 0.047 | 0.108 |
| PyTorch (torch.compile) | 0.404 | 4.520 | 3.546 | 2.094 |
| JAX (jit) | 0.502 | 7.380 | 0.447 | 0.045 |
| Python class + NumPy (eager) | — | 362.059 | — | 0.359 |
| Numba (parallel) | — | 8.991 | — | 0.395 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | A100 | 88.179 | 95.542 | 183.721 | 0 | 0 |
    | Parakeet (Python @dataclass) | A100 | 87.996 | 0.456 | 88.452 | 1 | 0 |
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | 32-core CPU | 124.714 | 0.000 | 124.714 | 0 | 0 |
    | Parakeet (Python @dataclass) | 32-core CPU | 119.734 | 0.000 | 119.734 | 0 | 0 |

### Idiomatic GC-Content (200M DNA bases)

![Idiomatic GC-Content (200M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.881 | 7.628 | 0.168 | 0.100 |
| Parakeet (Alphabet LUT) | 0.912 | 3.679 | 0.154 | 0.127 |
| Parakeet (loop) | 0.412 | 2.283 | 0.180 | 0.118 |
| PyTorch (eager) | 3.749 | 167.134 | 0.059 | 0.168 |
| PyTorch (torch.compile) | 0.387 | 36.422 | 0.419 | 0.815 |
| JAX (jit) | 0.326 | 204.579 | 0.270 | 0.177 |
| NumPy (broadcast) | — | 234.762 | — | 0.234 |
| Numba (parallel) | — | 1.535 | — | 0.362 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 81.569 | 81.098 | 162.666 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 73.547 | 76.782 | 150.329 | 0 | 0 |
    | Parakeet (loop) | A100 | 85.652 | 89.638 | 175.290 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 88.969 | 0.000 | 88.969 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 121.488 | 0.000 | 121.488 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 112.447 | 0.000 | 112.447 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.497 | 1.485 | 1.668 | 0.838 |
| Parakeet (native pandas inputs) | 4.832 | 1.679 | 0.006 | 0.002 |
| cuDF (GPU) | 24.035 | — | 0.028 | — |
| pandas (eager) | — | 3.240 | — | 0.005 |
| Polars | — | 8.326 | — | 0.011 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,300.359 | 333.827 | 1,634.185 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 830.071 | 0.000 | 830.071 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (4M and 6M rows)

![Outer alignment of default ranges (4M and 6M rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.405 | 1.749 | 0.318 | 0.136 |
| Parakeet (native pandas inputs) | 65.127 | 2.017 | 0.094 | 0.002 |
| cuDF (GPU) | 53.413 | — | 0.056 | — |
| pandas (eager) | — | 156.302 | — | 0.158 |
| Polars | — | 20.808 | — | 0.043 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 150.592 | 74.902 | 225.494 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 129.585 | 0.000 | 129.585 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5M rows)

![Static query and column arithmetic (5M rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.366 | 1.528 | 0.299 | 0.152 |
| Parakeet (native pandas input) | 22.820 | 2.781 | 0.025 | 0.003 |
| cuDF (GPU) | 4.045 | — | 0.006 | — |
| pandas (eager) | — | 63.696 | — | 0.098 |
| Polars | — | 3.450 | — | 0.006 |
| DuckDB | — | 16.348 | — | 0.023 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 105.652 | 187.155 | 292.807 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 146.530 | 0.000 | 146.530 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (20M rows)

![Dictionary-encoded indicator columns (20M rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.707 | 0.618 | 0.609 | 0.333 |
| Parakeet (native categorical input) | 17.553 | 0.566 | 0.233 | 0.002 |
| cuDF (GPU) | 8.915 | — | 0.013 | — |
| pandas (eager) | — | 145.415 | — | 0.150 |
| Polars | — | 6.248 | — | 0.008 |
| DuckDB | — | 184.268 | — | 0.202 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 456.857 | 131.017 | 587.874 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 192.431 | 1.096 | 193.527 | 5 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 320.692 | 0.000 | 320.692 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Dictionary labels {#20-dictionary-label-comparisons}

Host columns include conversion and transfer. Resident inputs already
contain integer codes, validity masks and labels. Both paths check all 64M results.

[`dictionary_columns.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/dictionary_columns.py)

<!-- measurements dictionary_columns -->

### Dictionary equality from native host columns (64M rows)

![Dictionary equality from native host columns (64M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 27.297 | 1.389 | 1.435 | 1.051 |
| Parakeet (Arrow input) | 100.798 | 50.564 | 0.490 | 0.253 |
| cuDF (GPU Categorical) | 7.408 | — | 0.039 | — |
| pandas Categorical | — | 14.210 | — | 0.015 |
| PyArrow (compute) | — | 1,234.892 | — | 1.186 |
| Polars (Categorical) | — | 26.749 | — | 0.037 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,208.074 | 120.627 | 1,328.701 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 215.888 | 126.619 | 342.507 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 857.458 | 0.000 | 857.458 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 193.632 | 0.000 | 193.632 | 0 | 0 |

### Dictionary equality from resident integer codes (64M rows)

![Dictionary equality from resident integer codes (64M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.312 | 1.232 | 0.210 | 0.084 |
| JAX jit (static dictionary) | 0.281 | 7.944 | 0.087 | 0.050 |
| PyTorch (static dictionary) | 0.265 | 10.417 | 0.036 | 0.009 |
| PyTorch (torch.compile) | 0.188 | 24.456 | 2.990 | 2.136 |
| Numba (parallel) | — | 5.088 | — | 0.505 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 140.969 | 65.802 | 206.770 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 80.341 | 0.000 | 80.341 | 0 | 0 |

<!-- end measurements -->

## Climate arrays {#23-labeled-climate-arrays}

Align fields by dimension name, then compute temperature changes or spatial
means. Resident arrays omit xarray metadata handling.

[`labeled_arrays.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/labeled_arrays.py)

<!-- measurements labeled_arrays -->

### Weighted temperature differences (192 × 512 × 512)

![Weighted temperature differences (192 × 512 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.028 | 3.842 | 1.522 | 1.091 |
| Parakeet (resident arrays) | 0.618 | 3.429 | 0.124 | 0.150 |
| xarray with CuPy | 1.602 | — | 0.304 | — |
| JAX (jit) | 0.332 | 79.210 | 0.667 | 0.117 |
| PyTorch (eager) | 1.196 | 38.362 | 0.042 | 0.043 |
| PyTorch (torch.compile) | 0.232 | 2.275 | 3.878 | 2.301 |
| xarray with NumPy | — | 192.761 | — | 0.198 |
| Numba (parallel) | — | 12.797 | — | 0.890 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,153.631 | 327.165 | 1,480.795 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 115.211 | 0.765 | 115.975 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 933.131 | 0.000 | 933.131 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 143.386 | 0.000 | 143.386 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (512 × 512 × 384)

![Datetime range and 4 × 3 spatial means (512 × 512 × 384)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.927 | 2.918 | 0.766 | 0.285 |
| Parakeet (resident arrays) | 0.252 | 1.778 | 0.273 | 0.180 |
| xarray with CuPy | 1.938 | — | 0.170 | — |
| JAX (jit) | 0.576 | 56.224 | 0.537 | 0.074 |
| PyTorch (eager) | 1.723 | 55.473 | 0.076 | 0.057 |
| PyTorch (torch.compile) | 0.290 | 20.479 | 1.234 | 0.851 |
| xarray with NumPy | — | 638.810 | — | 0.653 |
| Numba (parallel) | — | 0.981 | — | 0.585 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 410.141 | 345.565 | 755.706 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 110.063 | 157.594 | 267.657 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 278.374 | 0.000 | 278.374 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 175.364 | 0.000 | 175.364 | 0 | 0 |

<!-- end measurements -->

## Posting indexes {#25-typed-posting-indexes}

Build an index of distinct values per key and return query sums to the host.
CUDA timings include transfers. Python sets provide the reference.

[`local_containers.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Posting index from host arrays (262,144 entries × 131,072 queries)

![Posting index from host arrays (262,144 entries × 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.429 | 0.800 | 7.022 | 1.456 |
| CuPy | 1.869 | — | 0.923 | — |
| PyTorch (unique + bincount) | 2.336 | 2.948 | 0.141 | 0.009 |
| JAX (jit sort + segment_sum) | 1.644 | 8.118 | 0.153 | 0.179 |
| NumPy | — | 35.908 | — | 0.044 |
| Numba (parallel) | — | 0.241 | — | 2.032 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,943.996 | 475.255 | 2,419.251 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,316.519 | 0.000 | 1,316.519 | 0 | 0 |

<!-- end measurements -->

## Variable-length inputs {#27-irregular-histories-token-counts-and-grouped-products}

Multiply matrices of varying height, sum matching events in each history’s
last 50 ticks or count non-padding tokens. Inputs include empty groups.

[`ragged_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (128 groups, 512 × 256 weights)

![Packed grouped products (128 groups, 512 × 256 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.829 | 5.654 | 1.318 | 1.089 |
| Parakeet (per-group loop) | 19.556 | 5.594 | 1.462 | 0.113 |
| JAX ragged_dot | 10.475 | 269.499 | 8.549 | 0.296 |
| PyTorch (grouped matmul) | 4.253 | 5.878 | 0.032 | 0.016 |
| Numba (parallel) | — | 20.160 | — | 0.721 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,142.600 | 151.062 | 1,293.662 | 0 | 0 |
    | Parakeet (per-group loop) | A100 | 291.730 | 1,138.244 | 1,429.974 | 0 | 0 |
    | Parakeet | 32-core CPU | 938.177 | 0.000 | 938.177 | 0 | 0 |
    | Parakeet (per-group loop) | 32-core CPU | 100.967 | 0.000 | 100.967 | 0 | 0 |

### Windowed event sums (524,288 histories)

![Windowed event sums (524,288 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.547 | 2.785 | 0.949 | 0.753 |
| Parakeet (comprehension) | 0.524 | 2.521 | 0.212 | 0.125 |
| CuPy | 2.564 | — | 0.644 | — |
| PyTorch (eager) | 2.381 | 89.453 | 0.106 | 0.135 |
| PyTorch (torch.compile) | 1.785 | 57.653 | 3.462 | 2.371 |
| JAX (jit) | 1.206 | 58.102 | 0.446 | 0.104 |
| NumPy | — | 171.739 | — | 0.180 |
| Numba (parallel) | — | 2.187 | — | 0.611 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 879.614 | 63.174 | 942.789 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 114.877 | 91.294 | 206.171 | 0 | 0 |
    | Parakeet | 32-core CPU | 745.244 | 0.000 | 745.244 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 119.657 | 0.000 | 119.657 | 0 | 0 |

### Non-padding token counts (524,288 rows)

![Non-padding token counts (524,288 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.232 | 0.431 | 0.156 | 0.095 |
| Parakeet (comprehension) | 0.234 | 0.430 | 0.091 | 0.092 |
| CuPy | 1.610 | — | 0.215 | — |
| PyTorch (eager) | 1.497 | 57.593 | 0.010 | 0.057 |
| PyTorch (torch.compile) | 1.324 | 56.528 | 0.318 | 0.740 |
| JAX (jit) | 1.046 | 53.260 | 0.048 | 0.082 |
| NumPy | — | 72.900 | — | 0.071 |
| Numba (parallel) | — | 1.212 | — | 0.346 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 86.113 | 64.951 | 151.065 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 86.173 | 0.311 | 86.483 | 1 | 0 |
    | Parakeet | 32-core CPU | 91.154 | 0.000 | 91.154 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 88.469 | 0.000 | 88.469 | 0 | 0 |

<!-- end measurements -->

## JSON parsing {#28-data-parallel-json-and-ndjson-parsing}

Locate structural characters, parse log lines into typed columns or extract
nested fields. The checks use NumPy for structural positions and Python’s
`json.loads` for field values.

[`json_parsing.py`](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300k nested objects)

![JSON structural indexing (22.6 MB, 300k nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.561 | 62.161 | 1.749 | 1.173 |
| CuPy (vectorized) | 10.775 | — | 1.190 | — |
| PyTorch (CUDA vectorized) | 114.117 | — | 0.252 | — |
| JAX (jit associative_scan) | 8.046 | 236.451 | 4.998 | 0.497 |
| NumPy (vectorized) | — | 614.856 | — | 0.615 |
| PyTorch (vectorized) | — | 502.293 | — | 0.474 |
| Numba (serial scan) | — | 92.729 | — | 0.544 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,186.007 | 527.202 | 1,713.210 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 970.130 | 0.000 | 970.130 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500k records)

![NDJSON log to typed columns (27.7 MB, 500k records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.685 | 2.700 | 1.190 | 0.866 |
| CuPy RawKernel (parallel line parse) | 0.815 | — | 0.081 | — |
| cuDF (GPU read_json) | 31.248 | — | 0.120 | — |
| Python (json.loads) | — | 1,528.969 | — | 1.528 |
| orjson (loads) | — | 447.072 | — | 0.454 |
| pandas (read_json) | — | 776.393 | — | 0.792 |
| PyArrow (read_json) | — | 30.732 | — | 0.036 |
| Polars (read_ndjson) | — | 19.413 | — | 0.038 |
| Numba (parallel) | — | 19.049 | — | 2.896 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 1,000.133 | 178.957 | 1,179.091 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 858.920 | 0.000 | 858.920 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300k records)

![Nested JSON array extraction (22.6 MB, 300k records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.311 | 64.962 | 1.007 | 0.482 |
| Python (json.loads + extract) | 882.317 | 640.572 | 0.881 | 0.650 |
| orjson (loads + extract) | 633.267 | 471.745 | 0.631 | 0.473 |
| pandas (json_normalize) | — | 2,388.049 | — | 2.480 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 718.393 | 262.241 | 980.634 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 406.451 | 0.000 | 406.451 | 0 | 0 |

<!-- end measurements -->

## First calls and shape reuse {#cold-compile-times-first-call-vs-warmed-runtime}

Successive shapes run in one CPU process. A first call at a new shape
includes compilation only if it needs a new specialization.
[Measure compilation](api.md#parakeet.measure_compilation)

<!-- measurements shape_reuse -->

### Exact 1-NN search

256 × 3 · 1,024 × 3

![Exact 1-NN search](assets/release/shape_reuse-nn-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.138 | 1.116 |
| Parakeet (comprehension) | 0.067 | 0.268 |
| Parakeet (parallel primitives) | 0.072 | 0.268 |
| Parakeet (mapped kernel) | 0.070 | 0.260 |
| Parakeet (for loop) | 0.133 | 0.268 |
| Numba (parallel) | 0.034 | 0.731 |
| Faiss (IndexFlatL2) | 0.049 | 0.001 |
| SciPy (cKDTree) | 2.173 | 0.003 |
| scikit-learn (brute) | 2.795 | 0.011 |
| PyKeOps | 5.993 | 5.399 |
| NumPy | 7.197 | 0.009 |
| PyTorch (cdist) | 58.030 | 0.060 |
| torch.compile | 0.319 | 3.104 |
| PyTorch (blocked GEMM) | 63.046 | 0.047 |
| torch.compile (blocked GEMM) | 15.000 | 0.121 |
| JAX jit (blocked GEMM) | 0.305 | 0.075 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 979.483 | 0.000 | 979.483 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 264.614 | 0.000 | 264.614 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 265.733 | 0.000 | 265.733 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 257.568 | 0.000 | 257.568 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 265.094 | 0.000 | 265.094 | 0 | 0 |

### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.452 | 1.190 |
| Parakeet (nn helpers) | 0.372 | 0.095 |
| Parakeet (comprehension) | 0.131 | 0.338 |
| Parakeet (parallel primitives) | 0.311 | 0.090 |
| Parakeet (for loop) | 0.338 | 0.181 |
| Numba (parallel) | 6.010 | 1.157 |
| PyKeOps | 5.993 | 5.434 |
| SciPy (cdist) | 1.334 | 0.005 |
| NumPy | 7.641 | 0.008 |
| PyTorch (cdist) | 74.935 | 0.097 |
| torch.compile | 0.108 | 0.984 |
| PyTorch (blocked GEMM) | 79.989 | 0.069 |
| torch.compile (blocked GEMM) | 20.996 | 0.144 |
| JAX jit (blocked GEMM) | 0.738 | 0.051 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,185.833 | 0.000 | 1,185.833 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 91.460 | 0.000 | 91.460 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 335.260 | 0.000 | 335.260 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 86.447 | 0.000 | 86.447 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 177.955 | 0.000 | 177.955 | 0 | 0 |

### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.918 | 0.270 |
| Parakeet (comprehension) | 0.915 | 0.002 |
| Parakeet (parallel primitives) | 0.918 | 0.002 |
| Parakeet (mapped kernel) | 0.920 | 0.002 |
| Parakeet (for loop) | 0.920 | 0.001 |
| Numba (parallel) | 11.262 | 0.010 |
| Faiss (IndexFlatL2) | 8.037 | 0.012 |
| SciPy (cKDTree) | 9.655 | 0.010 |
| scikit-learn (brute) | 128.835 | 0.107 |
| PyKeOps | 5.999 | 5.384 |
| NumPy | 307.464 | 0.312 |
| PyTorch (cdist) | 81.005 | 0.093 |
| torch.compile | 0.537 | 0.868 |
| PyTorch (blocked GEMM) | 294.684 | 0.256 |
| torch.compile (blocked GEMM) | 1.116 | 0.856 |
| JAX jit (blocked GEMM) | 3.471 | 0.063 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 264.843 | 0.000 | 264.843 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.571 | 0.003 |
| Parakeet (nn helpers) | 2.617 | 0.003 |
| Parakeet (comprehension) | 1.730 | 0.003 |
| Parakeet (parallel primitives) | 1.572 | 0.003 |
| Parakeet (for loop) | 3.996 | 0.005 |
| Numba (parallel) | 5.106 | 0.010 |
| PyKeOps | 4.741 | 5.431 |
| SciPy (cdist) | 73.794 | 0.074 |
| NumPy | 327.426 | 0.329 |
| PyTorch (cdist) | 91.011 | 0.148 |
| torch.compile | 3.380 | 0.969 |
| PyTorch (blocked GEMM) | 304.948 | 0.309 |
| torch.compile (blocked GEMM) | 1.356 | 1.017 |
| JAX jit (blocked GEMM) | 4.199 | 0.071 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Causal self-attention

3 inputs · 1 × 4 × 512 × 64 each

![Causal self-attention](assets/release/shape_reuse-causal-1-4-512-64.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.326 | 0.315 |
| Parakeet (nn helpers) | 0.328 | 0.418 |
| Parakeet (parallel primitives) | 0.349 | 0.339 |
| Numba (parallel) | 5.989 | 0.939 |
| NumPy | 5.348 | 0.032 |
| PyTorch SDPA | 179.319 | 0.297 |
| torch.compile | 151.812 | 0.334 |
| JAX jit (causal SDPA) | 1.161 | 0.068 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 307.207 | 0.000 | 307.207 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 414.438 | 0.000 | 414.438 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 335.206 | 0.000 | 335.206 | 0 | 0 |

### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.695 | 0.226 |
| Parakeet (nn helpers) | 0.703 | 0.080 |
| Parakeet (parallel primitives) | 0.695 | 0.231 |
| Numba (parallel) | 35.998 | 0.587 |
| NumPy | 2.961 | 0.013 |
| PyTorch (cross_entropy) | 11.998 | 0.035 |
| torch.compile | 20.992 | 1.030 |
| JAX jit (blocked logsumexp) | 1.823 | 0.074 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 221.792 | 0.000 | 221.792 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 76.581 | 0.000 | 76.581 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 227.284 | 0.000 | 227.284 | 0 | 0 |

### GBDT histogram split

3 inputs · 262,144 each

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.058 | 0.179 |
| Parakeet (comprehension) | 0.045 | 0.169 |
| Parakeet (array expressions) | 0.113 | 0.173 |
| Parakeet (for loop) | 0.056 | 0.173 |
| Numba (parallel) | 17.996 | 1.319 |
| Numba (serial) | 0.278 | 0.297 |
| NumPy | 0.745 | 0.001 |
| PyTorch (scatter_add) | 0.642 | 0.001 |
| torch.compile | 0.643 | 0.878 |
| JAX jit (segment sum) | 0.435 | 0.055 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 175.525 | 0.000 | 175.525 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 165.708 | 0.000 | 165.708 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 169.977 | 0.000 | 169.977 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 170.172 | 0.000 | 170.172 | 0 | 0 |

<!-- end measurements -->

## Hardware and methodology {#hardware-methodology-and-raw-data}

Both Google Cloud runs use matched inputs. The CPU uses one thread per
physical core. CUDA calls synchronize before timing ends. The suite normally
times five calls and caps repeats for calls over two seconds. It skips some
very slow comparators. A second pass uses `PARAKEET_BLAS=0`.

[Comparison setup](https://github.com/iskandr/parakeet/blob/v2.5.0/benchmarks/README.md#reproducing-the-a100-comparisons) · [Release source](https://github.com/iskandr/parakeet/tree/v2.5.0/benchmarks) · [Earlier results](benchmarks-archive.md)

<!-- hardware records -->

Measured commit [`60f4a26bc20b`](https://github.com/iskandr/parakeet/commit/60f4a26bc20b6266a2da1d1b3fd05e3f31362a9d).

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
