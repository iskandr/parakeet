# Full benchmark results

Parakeet v2.8.0 was measured on an NVIDIA A100 and a 32-core CPU.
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

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/algebraic_gallery.py#L44) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/release_comparison.py#L611)

<!-- measurements nn -->

12,288 × 32 · 49,152 × 32

![Exact 1-NN search](assets/bench-suite-1nn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 9.951 | 108.994 | 1.663 | 1.390 |
| Parakeet (comprehension) | 9.960 | 112.225 | 0.164 | 0.397 |
| Parakeet (parallel primitives) | 9.914 | 112.116 | 0.594 | 0.383 |
| Parakeet (mapped kernel) | 9.922 | 111.825 | 0.151 | 0.381 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 12.198 | 336.567 | 0.191 | 0.355 |
| torch.compile | 5.833 | 217.482 | 9.059 | 15.400 |
| PyTorch (blocked GEMM) | 14.551 | 4,902.937 | 0.015 | 4.882 |
| torch.compile (broadcast) | 18.609 | — | 4.506 | — |
| JAX jit | 32.759 | — | 4.753 | — |
| JAX jit (blocked GEMM) | 8.126 | 166.705 | 2.794 | 0.352 |
| Faiss (IndexFlatL2) | 4.798 | 143.986 | 0.078 | 0.190 |
| PyKeOps | 15.335 | 328.305 | 0.141 | 5.936 |
| Numba (parallel) | — | 476.563 | — | 1.953 |
| SciPy (cKDTree) | — | 1,092.203 | — | 1.124 |
| scikit-learn (brute) | — | 1,799.924 | — | 1.860 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 406.182 | — | 1.507 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 1,141.776 | 483.417 | 1,625.193 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 144.940 | 1.805 | 146.745 | 4 | 0 |
    | Parakeet (parallel primitives) | A100 | 128.808 | 449.262 | 578.070 | 0 | 0 |
    | Parakeet (mapped kernel) | A100 | 132.067 | 1.806 | 133.873 | 4 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,107.721 | 0.000 | 1,107.721 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 279.722 | 0.000 | 279.722 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 270.600 | 0.000 | 270.600 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 264.448 | 0.000 | 264.448 | 0 | 0 |

<!-- end measurements -->

## Gaussian kernel regression {#gaussian-rbf-kernel-regression}

Average the training targets using distance-based weights. The CUDA
comprehension computes and normalizes the weights in one kernel.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/algebraic_gallery.py#L201) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/release_comparison.py#L611)

<!-- measurements rbf -->

8,192 × 32 · 32,768 × 32 · 32,768 × 4

![Gaussian RBF kernel regression](assets/bench-suite-rbf-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 12.365 | 48.414 | 0.927 | 1.341 |
| Parakeet (nn helpers) | 11.627 | 48.888 | 0.155 | 0.147 |
| Parakeet (comprehension) | 11.572 | 109.221 | 0.848 | 0.467 |
| Parakeet (parallel primitives) | 11.593 | 48.709 | 0.149 | 0.143 |
| CuPy | Memory limit | — | — | — |
| PyTorch (cdist) | 11.475 | 426.257 | 0.033 | 0.482 |
| torch.compile | 3.828 | 175.929 | 4.686 | 1.287 |
| PyTorch (blocked GEMM) | 13.071 | 3,224.815 | 0.025 | 3.028 |
| torch.compile (broadcast) | 9.894 | — | 5.326 | — |
| JAX jit | 17.028 | — | 1.710 | — |
| JAX jit (blocked GEMM) | 6.112 | 246.991 | 2.551 | 0.343 |
| PyKeOps | 11.111 | 283.369 | 0.117 | 6.207 |
| Numba (parallel) | — | 321.978 | — | 1.502 |
| SciPy (cdist) | — | 4,696.716 | — | 4.951 |
| NumPy | — | Memory limit | — | — |
| torch.compile (blocked GEMM) | — | 324.656 | — | 1.445 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 128.242 | 780.147 | 908.388 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 135.636 | 1.422 | 137.058 | 3 | 0 |
    | Parakeet (comprehension) | A100 | 129.463 | 701.345 | 830.808 | 0 | 0 |
    | Parakeet (parallel primitives) | A100 | 129.334 | 1.429 | 130.763 | 3 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,285.679 | 0.000 | 1,285.679 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 94.835 | 0.000 | 94.835 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 348.246 | 0.000 | 348.246 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 90.572 | 0.000 | 90.572 | 0 | 0 |

<!-- end measurements -->

## Causal self-attention {#causal-self-attention}

Each token attends only to itself and earlier tokens. Both Parakeet
implementations use online softmax on CUDA.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/algebraic_gallery.py#L483) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/release_comparison.py#L611)

<!-- measurements causal -->

3 inputs · 8 × 16 × 2,048 × 64 each

![Causal self-attention](assets/bench-suite-causal-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 4.082 | 62.178 | 2.278 | 0.384 |
| Parakeet (nn helpers) | 4.080 | 62.723 | 0.182 | 0.179 |
| Parakeet (parallel primitives) | 3.264 | 62.399 | 2.335 | 0.424 |
| CuPy | 40.323 | — | 1.115 | — |
| PyTorch SDPA | 3.368 | 7,963.563 | 0.013 | 9.288 |
| torch.compile | 3.449 | 7,564.361 | 0.136 | 8.234 |
| JAX jit | 6.610 | — | 2.614 | — |
| JAX jit (causal SDPA) | 6.617 | 594.090 | 0.677 | 0.526 |
| Numba (parallel) | — | 549.387 | — | 1.866 |
| NumPy | — | 3,786.463 | — | 4.159 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 161.290 | 2,103.488 | 2,264.778 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 165.258 | 3.894 | 169.152 | 3 | 0 |
    | Parakeet (parallel primitives) | A100 | 247.422 | 2,075.004 | 2,322.426 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 310.373 | 0.000 | 310.373 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 112.502 | 0.000 | 112.502 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 357.304 | 0.000 | 357.304 | 0 | 0 |

<!-- end measurements -->

## Tree splits and training {#gbdt-histogram-split-and-decision-tree-training}

The split test bins gradients and Hessians and selects the best threshold.
The tree tests compare balanced and skewed data. Parakeet starts with host
arrays and returns the tree to the host. XGBoost starts with a prepared matrix.

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/algebraic_gallery.py#L293) · [`cudatree_gbdt.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/cudatree_gbdt.py#L311) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/release_comparison.py#L611) · [`tree_models.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/tree_models.py#L137)

<!-- measurements split,trees -->

3 inputs · 16M each

![GBDT histogram split](assets/bench-suite-split-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel primitives) | 0.713 | 2.056 | 0.518 | 0.190 |
| Parakeet (comprehension) | 0.690 | 2.032 | 0.395 | 0.176 |
| Parakeet (array expressions) | 0.821 | 2.058 | 0.182 | 0.180 |
| Parakeet (for loop) | 0.824 | 2.104 | 0.288 | 0.180 |
| CuPy | 6.736 | — | 1.116 | — |
| PyTorch (scatter_add) | 10.627 | 37.623 | 0.068 | 0.038 |
| torch.compile | 5.370 | 38.586 | 0.840 | 0.945 |
| JAX jit | 6.868 | — | 0.428 | — |
| JAX jit (segment sum) | 8.663 | 43.274 | 0.507 | 0.098 |
| Numba (parallel) | — | 7.219 | — | 1.366 |
| Numba (serial) | — | 20.280 | — | 0.328 |
| NumPy | — | 59.075 | — | 0.060 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | A100 | 179.304 | 329.830 | 509.134 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 169.135 | 217.318 | 386.452 | 1 | 0 |
    | Parakeet (array expressions) | A100 | 171.492 | 1.645 | 173.138 | 4 | 0 |
    | Parakeet (for loop) | A100 | 170.033 | 109.555 | 279.589 | 2 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 182.669 | 0.000 | 182.669 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 170.362 | 0.000 | 170.362 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 173.875 | 0.000 | 173.875 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 174.132 | 0.000 | 174.132 | 0 | 0 |

### Single-tree training on balanced data

250k rows × 32 features, depth 6

![Single-tree training on balanced data](assets/bench-trees-balanced-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 629.010 | 48.616 | 3.621 | 1.645 |
| Parakeet (BFS->DFS) | 631.310 | 50.913 | 2.808 | 0.972 |
| XGBoost (CUDA hist, 1 tree) | 8.493 | — | 0.059 | — |
| CatBoost (CUDA, 1 tree) | 1,215.312 | — | 0.356 | — |
| CatBoost (CPU, 1 tree) | — | 143.497 | — | 0.206 |
| scikit-learn (HistGB) | — | 389.747 | — | 0.436 |
| LightGBM (1 tree) | — | 10.677 | — | 0.804 |
| XGBoost (hist, 1 tree) | — | 3.715 | — | 0.382 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pure BFS) | A100 | 2,122.526 | 188.603 | 2,311.129 | 0 | 0 |
    | Parakeet (BFS->DFS) | A100 | 1,399.833 | 355.334 | 1,755.168 | 7 | 0 |
    | Parakeet (pure BFS) | 32-core CPU | 1,449.886 | 0.000 | 1,449.886 | 0 | 0 |
    | Parakeet (BFS->DFS) | 32-core CPU | 914.974 | 0.000 | 914.974 | 0 | 0 |

### Single-tree training on skewed data

250k rows × 32 features, depth 6

![Single-tree training on skewed data](assets/bench-trees-skewed-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pure BFS) | 354.838 | 22.055 | 0.415 | 0.028 |
| Parakeet (BFS->DFS) | 352.310 | 19.042 | 0.376 | 0.025 |
| XGBoost (CUDA hist, 1 tree) | 7.451 | — | 0.009 | — |
| CatBoost (CUDA, 1 tree) | 1,208.282 | — | 0.291 | — |
| CatBoost (CPU, 1 tree) | — | 141.016 | — | 0.161 |
| scikit-learn (HistGB) | — | 386.541 | — | 0.390 |
| LightGBM (1 tree) | — | 26.108 | — | 0.137 |
| XGBoost (hist, 1 tree) | — | 3.320 | — | 0.072 |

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

[`algebraic_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/algebraic_gallery.py#L617) · [`release_comparison.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/release_comparison.py#L611)

<!-- measurements cce -->

8,192 × 512 · 512 × 32,768 · 8,192

![Linear cross-entropy](assets/bench-suite-cce-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 16.008 | 133.137 | 2.618 | 0.341 |
| Parakeet (nn helpers) | 13.633 | 132.304 | 0.134 | 0.214 |
| Parakeet (parallel primitives) | 12.469 | 132.330 | 0.631 | 0.369 |
| CuPy | 19.276 | — | 0.927 | — |
| PyTorch (cross_entropy) | 6.011 | 212.463 | 0.007 | 0.316 |
| torch.compile | 3.897 | 143.062 | 2.078 | 1.356 |
| JAX jit | 4.395 | — | 2.317 | — |
| JAX jit (blocked logsumexp) | 7.571 | 128.596 | 1.638 | 0.204 |
| Numba (parallel) | — | 821.721 | — | 1.592 |
| NumPy | — | 889.369 | — | 0.923 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,129.071 | 466.226 | 2,595.298 | 0 | 0 |
    | Parakeet (nn helpers) | A100 | 112.605 | 1.319 | 113.924 | 2 | 0 |
    | Parakeet (parallel primitives) | A100 | 145.408 | 465.979 | 611.387 | 1 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 201.278 | 0.000 | 201.278 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 79.771 | 0.000 | 79.771 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 231.309 | 0.000 | 231.309 | 0 | 0 |

<!-- end measurements -->

## nanoGPT training {#end-to-end-nanogpt-training-nvidia-a100}

One step includes the forward pass, backpropagation and an Adam update.
The first gradients and updates are checked against eager PyTorch FP32.
Launch counts include generated and vendor kernels.

[`nanogpt.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/nanogpt.py#L47) · [Parakeet training](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/nanogpt_bench.py#L352) · [PyTorch and JAX](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/nanogpt_bench.py#L610)

<!-- measurements nanogpt -->

### nanoGPT · 2 layers (batch 16, 64 tokens, width 128)

![nanoGPT · 2 layers (batch 16, 64 tokens, width 128)](assets/bench-suite-nanogpt-small-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 9.568 | 10.764 | 0.528 | 0.022 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 2.491 | 12.590 | 9.120 | 3.504 | 7.2e-08 | 9.2e-08 | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 3.012 | 11.816 | 6.197 | 2.341 | 5.8e-08 | 7.6e-08 | 172 |
| Parakeet NumPy functional TF32 | 2.869 | Not run on this backend | 5.764 | — | 7.7e-05 | — | 162 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 2.993 | Not run on this backend | 6.565 | — | 7.6e-05 | — | 172 |
| torch.compile FP32 | 4.354 | 8.708 | 17.125 | 20.280 | 6e-08 | 5.8e-08 | — |
| torch.compile TF32 | 4.406 | — | 6.154 | — | 7.1e-05 | — | — |
| torch.compile SDPA TF32 | 4.484 | — | 10.640 | — | 7e-05 | — | — |
| JAX jit FP32 | 2.441 | 14.564 | 58.263 | 0.555 | 1e-07 | 1e-07 | — |
| JAX jit TF32 | 1.830 | — | 18.501 | — | 7.3e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,612.967 | 3,122.390 | 8,735.357 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 3,411.049 | 2,583.846 | 5,994.895 | 16 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 2,905.340 | 2,630.471 | 5,535.811 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,680.970 | 2,684.077 | 6,365.047 | 20 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,450.299 | 0.000 | 3,450.299 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,287.301 | 0.000 | 2,287.301 | 0 | 0 |

### nanoGPT · 4 layers (batch 32, 128 tokens, width 256)

![nanoGPT · 4 layers (batch 32, 128 tokens, width 256)](assets/bench-suite-nanogpt-med-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 21.732 | 71.576 | 0.035 | 0.093 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 11.522 | 65.634 | 5.072 | 2.870 | 1.5e-07 | 1.7e-07 | 285 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 12.588 | 63.538 | 4.894 | 2.872 | 1.9e-07 | 2e-07 | 308 |
| Parakeet NumPy functional TF32 | 5.943 | Not run on this backend | 4.817 | — | 7.8e-05 | — | 293 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 6.258 | Not run on this backend | 4.598 | — | 7.8e-05 | — | 316 |
| torch.compile FP32 | 8.505 | 46.232 | 12.887 | 7.869 | 1.6e-07 | 1.2e-07 | — |
| torch.compile TF32 | 7.331 | — | 10.077 | — | 7.5e-05 (3 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 7.513 | — | 10.636 | — | 7.4e-05 | — | — |
| JAX jit FP32 | 11.742 | 119.110 | 87.976 | 0.832 | 1.8e-07 | 2.1e-07 | — |
| JAX jit TF32 | 5.743 | — | 27.336 | — | 7.8e-05 | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 4,446.945 | 251.827 | 4,698.772 | 36 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 4,394.738 | 157.756 | 4,552.494 | 42 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 3,658.762 | 812.909 | 4,471.671 | 37 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,637.586 | 631.264 | 4,268.850 | 46 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 2,735.531 | 0.000 | 2,735.531 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 2,744.298 | 0.000 | 2,744.298 | 0 | 0 |

### nanoGPT · 6 layers (batch 32, 256 tokens, width 384)

![nanoGPT · 6 layers (batch 32, 256 tokens, width 384)](assets/bench-suite-nanogpt-large-a100.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) | A100 update RMS | 32-core CPU update RMS | A100 launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager FP32 | 54.172 | 381.179 | 0.069 | 0.593 | 0 | 0 | — |
| Parakeet NumPy functional FP32 | 47.301 | 378.150 | 6.227 | 3.712 | 1.8e-07 | 1.5e-07 | 389 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 47.581 | 316.425 | 6.078 | 3.655 | 2e-07 | 1.4e-07 | 424 |
| Parakeet NumPy functional TF32 | 18.930 | Not run on this backend | 5.983 | — | 8.2e-05 (4 outlier leaves) | — | 413 |
| Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | 20.343 | Not run on this backend | 4.982 | — | 8.2e-05 (6 outlier leaves) | — | 448 |
| torch.compile FP32 | 45.683 | 252.715 | 17.610 | 10.401 | 1.8e-07 | 1.3e-07 | — |
| torch.compile TF32 | 15.866 | — | 15.881 | — | 8.2e-05 (5 outlier leaves) | — | — |
| torch.compile SDPA TF32 | 17.304 | — | 12.400 | — | 8e-05 (4 outlier leaves) | — | — |
| JAX jit FP32 | 45.292 | 504.483 | 80.851 | 1.448 | 1.8e-07 | 1.5e-07 | — |
| JAX jit TF32 | 19.793 | — | 28.689 | — | 8.1e-05 (5 outlier leaves) | — | — |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet NumPy functional FP32 | A100 | 5,499.511 | 65.051 | 5,564.562 | 39 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | A100 | 5,484.601 | 66.060 | 5,550.661 | 43 | 0 |
    | Parakeet NumPy functional TF32 | A100 | 4,477.384 | 982.724 | 5,460.108 | 41 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) TF32 | A100 | 3,642.236 | 873.986 | 4,516.222 | 48 | 0 |
    | Parakeet NumPy functional FP32 | 32-core CPU | 3,247.829 | 0.000 | 3,247.829 | 0 | 0 |
    | Parakeet [`par.nn.Module`](api.md#parakeet.nn) FP32 | 32-core CPU | 3,203.084 | 0.000 | 3,203.084 | 0 | 0 |

<!-- end measurements -->

### CUDA compilers {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

Release runs use NVRTC. To compare NVRTC, NVCC and direct PTX, run
`python -m benchmarks --device cuda --benchmarks cuda_compilers --reuse-comparators-from <nanogpt.json>`.

[`kernel_emit_ptx.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/parakeet/backends/kernel_emit_ptx.py) · [`cuda.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/parakeet/backends/cuda.py#L1128) · [`nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/nanogpt_bench.py#L848)

## PyTorch across compilers {#22-one-pytorch-function-across-compilers}

Run the same PyTorch functions through each compiler. The nanoGPT case
checks loss and gradients against eager PyTorch. The [training benchmark](#end-to-end-nanogpt-training-nvidia-a100)
also times the optimizer update.

[`torch_interop.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/torch_interop.py)

<!-- measurements torch_interop -->

### float16 dense product (1,280 × 1,280 × 1,280)

![float16 dense product (1,280 × 1,280 × 1,280)](assets/release/torch_interop-dense_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.324 | 3.699 | 0.286 | 0.136 |
| PyTorch matmul | 0.049 | 2,118.852 | 0.154 | 2.103 |
| torch.compile | 0.103 | 2,056.418 | 0.127 | 2.169 |
| JAX (jit) | 0.153 | 2.967 | 1.319 | 0.033 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 87.519 | 0.116 | 87.636 | 0 | 0 |
    | Parakeet | 32-core CPU | 128.710 | 0.000 | 128.710 | 0 | 0 |

### float16 batched product (64 × 128 × 256 × 128)

![float16 batched product (64 × 128 × 256 × 128)](assets/release/torch_interop-batched_float16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.328 | 0.551 | 0.104 | 0.111 |
| PyTorch matmul | 0.090 | 223.958 | 0.000 | 0.225 |
| torch.compile | 0.105 | 225.845 | 0.160 | 0.340 |
| JAX (jit) | 0.117 | 1.458 | 1.187 | 0.030 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 93.600 | 0.142 | 93.742 | 0 | 0 |
    | Parakeet | 32-core CPU | 107.060 | 0.000 | 107.060 | 0 | 0 |

### bfloat16 dense product (2,048 × 2,048 × 2,048)

![bfloat16 dense product (2,048 × 2,048 × 2,048)](assets/release/torch_interop-dense_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.360 | 8.113 | 0.169 | 0.118 |
| PyTorch matmul | 0.165 | 19.547 | 0.130 | 0.026 |
| torch.compile | 0.215 | 19.230 | 0.122 | 0.116 |
| JAX (jit) | 0.250 | 6.282 | 1.341 | 0.030 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 21.220 | 0.099 | 21.319 | 0 | 0 |
    | Parakeet | 32-core CPU | 105.604 | 0.000 | 105.604 | 0 | 0 |

### bfloat16 batched product (64 × 256 × 256 × 256)

![bfloat16 batched product (64 × 256 × 256 × 256)](assets/release/torch_interop-batched_bfloat16.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.369 | 1.621 | 0.035 | 0.114 |
| PyTorch matmul | 0.093 | 2.126 | 0.000 | 0.004 |
| torch.compile | 0.108 | 2.176 | 0.146 | 0.102 |
| JAX (jit) | 0.188 | 1.747 | 1.244 | 0.024 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 26.181 | 0.104 | 26.285 | 0 | 0 |
    | Parakeet | 32-core CPU | 109.600 | 0.000 | 109.600 | 0 | 0 |

### Indexed tanh forward and gradients (32,768 rows × 64 features)

![Indexed tanh forward and gradients (32,768 rows × 64 features)](assets/release/torch_interop-indexed_vjp.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (compiled VJP) | 1.670 | 3.426 | 0.003 | 0.268 |
| PyTorch eager | 0.493 | 1.678 | 0.001 | 0.002 |
| torch.compile | 0.448 | 1.469 | 1.358 | 1.707 |
| JAX (jit value_and_grad) | 0.228 | 2.911 | 0.219 | 0.075 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (compiled VJP) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (compiled VJP) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)

![Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)](assets/release/torch_interop-native_nanogpt.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native module) | 7.438 | 13.976 | 7.789 | 3.378 |
| PyTorch eager | 6.855 | 10.941 | 0.008 | 0.011 |
| torch.compile | 2.863 | 4.833 | 5.457 | 4.672 |
| JAX (jit value_and_grad) | 1.229 | 20.118 | 60.941 | 0.704 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native module) | A100 | 0.000 | 955.559 | 955.559 | 0 | 0 |
    | Parakeet (native module) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)

![PyTorch linear, tanh and mean (8,192 × 1,024 × 1,024)](assets/release/torch_interop-projection.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native torch.Tensor) | 2.215 | 11.379 | 2.628 | 1.341 |
| PyTorch eager | 1.385 | 11.369 | 0.090 | 0.011 |
| torch.compile | 1.378 | 8.286 | 4.102 | 3.131 |
| JAX (jit) | 1.246 | 9.526 | 8.353 | 0.044 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native torch.Tensor) | A100 | 2,004.751 | 485.259 | 2,490.010 | 0 | 0 |
    | Parakeet (native torch.Tensor) | 32-core CPU | 1,183.610 | 0.000 | 1,183.610 | 0 | 0 |

<!-- end measurements -->

## Bilateral filtering {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

Smooth each pixel using weights based on distance and intensity.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/diverse_algorithms.py#L139) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/diverse_suite.py#L332)

<!-- measurements bilateral -->

### 2D Bilateral Filter (3,072 × 3,072, 13×13)

![2D Bilateral Filter (3,072 × 3,072, 13×13)](assets/bench-suite-bilateral-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pixel loop) | 5.151 | 70.332 | 1.400 | 1.645 |
| Parakeet (2D comprehension) | 5.265 | 72.125 | 0.369 | 0.284 |
| PyTorch (CUDA eager) | 98.886 | — | 0.149 | — |
| PyTorch (CUDA torch.compile) | 28.434 | — | 3.592 | — |
| JAX (CUDA jit) | 13.229 | — | 11.899 | — |
| Numba (parallel) | — | 299.271 | — | 1.168 |
| PyTorch (shifted stencil) | — | 4,669.386 | — | 4.574 |
| PyTorch (torch.compile) | — | 1,419.239 | — | 16.636 |
| JAX (jit shifted stencil) | — | 925.940 | — | 1.270 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pixel loop) | A100 | 1,201.935 | 165.303 | 1,367.238 | 0 | 0 |
    | Parakeet (2D comprehension) | A100 | 200.190 | 158.722 | 358.912 | 0 | 0 |
    | Parakeet (per-pixel loop) | 32-core CPU | 1,560.669 | 0.000 | 1,560.669 | 0 | 0 |
    | Parakeet (2D comprehension) | 32-core CPU | 206.421 | 0.000 | 206.421 | 0 | 0 |

<!-- end measurements -->

## Sinkhorn optimal transport {#sinkhorn-optimal-transport}

Compare storing a cost matrix with recomputing distances at each iteration.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/diverse_algorithms.py#L221) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/diverse_suite.py#L498)

<!-- measurements sinkhorn -->

### Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)

![Sinkhorn Optimal Transport (2,048 × 2,048, 60 iters)](assets/bench-suite-sinkhorn-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (materialized cost matrix) | 3.407 | 20.529 | 2.403 | 0.492 |
| Parakeet (streaming O(N) memory) | 51.172 | 96.870 | 0.670 | 0.599 |
| PyTorch (CUDA eager) | 15.542 | — | 0.224 | — |
| PyTorch (CUDA torch.compile) | 3.256 | — | 0.716 | — |
| JAX (CUDA jit) | 5.141 | — | 0.413 | — |
| Numba (parallel online) | — | 455.527 | — | 2.097 |
| PyTorch (cdist + logsumexp) | — | 169.806 | — | 0.178 |
| PyTorch (torch.compile) | — | 63.362 | — | 1.079 |
| JAX (jit + logsumexp) | — | 92.145 | — | 0.219 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (materialized cost matrix) | A100 | 1,478.014 | 901.016 | 2,379.030 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | A100 | 337.613 | 273.141 | 610.754 | 0 | 0 |
    | Parakeet (materialized cost matrix) | 32-core CPU | 466.218 | 0.000 | 466.218 | 0 | 0 |
    | Parakeet (streaming O(N) memory) | 32-core CPU | 499.334 | 0.000 | 499.334 | 0 | 0 |

<!-- end measurements -->

## Lorenz trajectories {#lorenz-63-rk4-chaotic-ode-ensemble}

Integrate independent trajectories with fourth-order Runge–Kutta.
Each trajectory keeps its own state through the time loop.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/diverse_algorithms.py#L548) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/diverse_suite.py#L1030)

<!-- measurements lorenz -->

### Batched RK4 Lorenz ODE (1M × 500)

![Batched RK4 Lorenz ODE (1M × 500)](assets/bench-suite-lorenz-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-trajectory loop) | 5.241 | 64.630 | 0.205 | 0.221 |
| Parakeet (array expressions) | 6.763 | 64.977 | 0.362 | 0.315 |
| PyTorch (CUDA eager) | 454.348 | — | 0.467 | — |
| PyTorch (CUDA torch.compile) | 19.890 | — | 1.280 | — |
| JAX (CUDA jit) | 10.962 | — | 0.244 | — |
| Numba (parallel) | — | 368.544 | — | 0.813 |
| PyTorch (vectorized RK4) | — | 5,038.499 | — | 5.324 |
| PyTorch (torch.compile) | — | 79.985 | — | 1.568 |
| JAX (jit + fori_loop) | — | 446.744 | — | 0.508 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-trajectory loop) | A100 | 104.993 | 89.060 | 194.053 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 189.291 | 158.770 | 348.061 | 0 | 0 |
    | Parakeet (per-trajectory loop) | 32-core CPU | 154.199 | 0.000 | 154.199 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 247.378 | 0.000 | 247.378 | 0 | 0 |

<!-- end measurements -->

## Logistic regression {#l2-regularized-logistic-regression}

Gradient descent runs 50 full-batch steps with L2 regularization.
Scikit-learn runs L-BFGS to convergence.

[`diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/diverse_algorithms.py#L372) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/diverse_suite.py#L651)

<!-- measurements logreg -->

### L2 Logistic Regression (100k × 128, 50 steps)

![L2 Logistic Regression (100k × 128, 50 steps)](assets/bench-suite-logreg-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (fused single-pass) | 7.958 | 46.891 | 0.695 | 0.304 |
| Parakeet (autodiff) | 31.654 | 49.307 | 0.902 | 1.171 |
| Parakeet (closed-form grad) | 27.337 | 47.313 | 0.457 | 0.328 |
| PyTorch (CUDA autograd) | 36.288 | — | 0.097 | — |
| PyTorch (CUDA torch.compile) | 13.239 | — | 3.376 | — |
| JAX (CUDA jit + value_and_grad) | 8.352 | — | 1.033 | — |
| NumPy (vectorized GD) | — | 187.655 | — | 0.252 |
| Numba (parallel) | — | 41.816 | — | 1.090 |
| PyTorch (autograd GD) | — | 102.087 | — | 0.110 |
| PyTorch (torch.compile) | — | 67.245 | — | 1.665 |
| JAX (jit + value_and_grad) | — | 374.832 | — | 0.473 |
| scikit-learn (L-BFGS solver) | — | 96.124 | — | 0.098 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (fused single-pass) | A100 | 269.622 | 389.345 | 658.967 | 0 | 0 |
    | Parakeet (autodiff) | A100 | 570.336 | 288.100 | 858.436 | 1 | 0 |
    | Parakeet (closed-form grad) | A100 | 234.237 | 183.708 | 417.945 | 2 | 0 |
    | Parakeet (fused single-pass) | 32-core CPU | 254.330 | 0.000 | 254.330 | 0 | 0 |
    | Parakeet (autodiff) | 32-core CPU | 1,118.913 | 0.000 | 1,118.913 | 0 | 0 |
    | Parakeet (closed-form grad) | 32-core CPU | 278.514 | 0.000 | 278.514 | 0 | 0 |

<!-- end measurements -->

## Graphs and sequences {#sparse-graph-and-sequence-dynamic-programming}

Rank graph nodes, align time series and decode hidden states.
The Viterbi check covers both the final scores and the full state sequence.

[PageRank](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/diverse_algorithms.py#L61) · [Sequence alignment](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/diverse_algorithms.py#L422) · [`diverse_suite.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/diverse_suite.py#L200) · [`graph_sequence_gpu.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/graph_sequence_gpu.py)

<!-- measurements pagerank,dtw,viterbi -->

### Sparse graph PageRank (100k nodes, 2M edges)

![Sparse graph PageRank (100k nodes, 2M edges)](assets/release/pagerank-pagerank_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-node loop) | 3.808 | 6.653 | 0.352 | 1.202 |
| Parakeet (comprehension) | 4.080 | 7.533 | 0.332 | 0.154 |
| JAX (sorted segment sum) | 7.874 | — | 0.202 | — |
| CuPy (CSR SpMV) | 6.613 | — | 9.692 | — |
| PyTorch (CUDA sparse CSR mm) | 3.204 | — | 0.011 | — |
| SciPy (scipy.sparse CSR) | — | 53.654 | — | 0.059 |
| Numba (parallel) | — | 149.862 | — | 1.293 |
| PyTorch (sparse CSR mm) | — | 11.980 | — | 0.048 |
| JAX (jit segment_sum) | — | 83.642 | — | 0.147 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-node loop) | A100 | 231.016 | 105.729 | 336.745 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 219.019 | 97.283 | 316.302 | 1 | 0 |
    | Parakeet (per-node loop) | 32-core CPU | 1,027.782 | 0.000 | 1,027.782 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 143.516 | 0.000 | 143.516 | 0 | 0 |

### Batched Dynamic Time Warping (1k × 128)

![Batched Dynamic Time Warping (1k × 128)](assets/release/dtw-dtw_1000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-pair DP) | 0.651 | 1.766 | 0.386 | 0.449 |
| Parakeet (comprehension) | 0.617 | 1.793 | 0.399 | 0.149 |
| JAX (batched anti-diagonals) | 4.617 | 60.248 | 0.138 | 0.133 |
| PyTorch (CUDA anti-diagonals) | 76.570 | — | 0.101 | — |
| PyTorch (CUDA torch.compile) | 9.892 | — | 1.809 | — |
| Numba (parallel) | — | 1.826 | — | 0.721 |
| NumPy (anti-diagonal batched) | — | 543.722 | — | 0.533 |
| PyTorch (anti-diagonal batched) | — | 134.862 | — | 0.147 |
| PyTorch (torch.compile) | — | 17.931 | — | 2.445 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-pair DP) | A100 | 198.658 | 179.119 | 377.777 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 203.135 | 188.192 | 391.326 | 0 | 0 |
    | Parakeet (per-pair DP) | 32-core CPU | 443.733 | 0.000 | 443.733 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 144.277 | 0.000 | 144.277 | 0 | 0 |

### Batched HMM Viterbi (8k × 128 × 16)

![Batched HMM Viterbi (8k × 128 × 16)](assets/release/viterbi-viterbi_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-sequence DP) | 4.007 | 2.395 | 0.483 | 0.222 |
| Parakeet (comprehension) | 4.017 | 2.563 | 0.507 | 0.222 |
| JAX (jit + lax.scan) | 4.464 | 88.853 | 0.336 | 0.166 |
| PyTorch (CUDA batched vectorized) | 15.430 | — | 0.017 | — |
| PyTorch (CUDA torch.compile) | 16.284 | — | 1.290 | — |
| NumPy (batched vectorized) | — | 2,091.181 | — | 2.094 |
| Numba (parallel) | — | 18.218 | — | 1.083 |
| PyTorch (batched vectorized) | — | 103.076 | — | 0.174 |
| PyTorch (torch.compile) | — | 73.855 | — | 0.853 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-sequence DP) | A100 | 224.144 | 246.765 | 470.910 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 237.340 | 257.585 | 494.926 | 0 | 0 |
    | Parakeet (per-sequence DP) | 32-core CPU | 212.468 | 0.000 | 212.468 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 216.307 | 0.000 | 216.307 | 0 | 0 |

<!-- end measurements -->

## Scientific computing {#scientific-computing-numba-benchmark-suite-32-core-cpu}

These six kernels cover pricing, fractals, particle forces, diffusion, smoothing and clustering.

[Kernels](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/scientific_suite.py#L56) · [Comparisons](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/scientific_suite.py#L473)

<!-- measurements scientific -->

### Black-Scholes Option Pricing (20M float64)

![Black-Scholes Option Pricing (20M float64)](assets/bench-sci-blackscholes-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 0.950 | 47.808 | 2.321 | 1.735 |
| Parakeet (comprehension) | 0.937 | 52.744 | 0.191 | 0.177 |
| Parakeet (elementwise map) | 0.940 | 48.157 | 0.195 | 0.165 |
| PyTorch (eager) | 7.523 | 592.470 | 0.080 | 0.624 |
| PyTorch (torch.compile) | 1.018 | 23.551 | 3.404 | 2.441 |
| JAX (jit) | 1.133 | 46.564 | 0.218 | 0.119 |
| NumPy (broadcast) | — | 1,816.955 | — | 1.872 |
| Numba (parallel) | — | 50.835 | — | 0.826 |
| Numba (1T) | — | 911.119 | — | 1.112 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 2,184.289 | 108.920 | 2,293.209 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 87.661 | 96.765 | 184.427 | 0 | 0 |
    | Parakeet (elementwise map) | A100 | 88.868 | 99.838 | 188.706 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,536.997 | 0.000 | 1,536.997 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 129.744 | 0.000 | 129.744 | 0 | 0 |
    | Parakeet (elementwise map) | 32-core CPU | 123.282 | 0.000 | 123.282 | 0 | 0 |

### Mandelbrot Set (4,096 × 4,096, 100 iters)

![Mandelbrot Set (4,096 × 4,096, 100 iters)](assets/bench-sci-mandelbrot-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (2D grid map) | 1.249 | 54.916 | 0.173 | 0.056 |
| Parakeet (comprehension) | 1.393 | 54.685 | 0.225 | 0.149 |
| PyTorch (eager) | 345.152 | 15,282.499 | 0.378 | 15.072 |
| PyTorch (torch.compile) | 58.970 | 3,967.627 | 0.735 | 4.727 |
| JAX (jit) | 61.823 | 1,580.872 | 0.153 | 1.637 |
| NumPy (vectorized) | — | 29,894.329 | — | 29.332 |
| Numba (parallel) | — | 128.634 | — | 0.597 |
| Numba (1T) | — | 1,657.583 | — | 1.823 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (2D grid map) | A100 | 82.981 | 83.334 | 166.316 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 134.070 | 83.842 | 217.912 | 0 | 0 |
    | Parakeet (2D grid map) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 89.973 | 0.000 | 89.973 | 0 | 0 |

### Direct N-Body Force (12,288 Bodies, 151.0M Pairs)

![Direct N-Body Force (12,288 Bodies, 151.0M Pairs)](assets/bench-sci-nbody-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-body loop) | 0.377 | 2.807 | 0.364 | 0.003 |
| Parakeet (array expressions) | 0.388 | 6.121 | 0.358 | 0.136 |
| Parakeet (comprehension) | 0.437 | 6.270 | 0.361 | 0.146 |
| PyTorch (eager) | 16.920 | 2,359.070 | 0.032 | 2.412 |
| PyTorch (torch.compile) | 1.795 | 76.630 | 7.630 | 3.830 |
| JAX (jit) | 2.088 | 4,085.069 | 0.228 | 4.169 |
| NumPy (broadcast) | — | 7,561.175 | — | 7.535 |
| Numba (parallel) | — | 16.281 | — | 0.436 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-body loop) | A100 | 138.691 | 217.636 | 356.327 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 138.761 | 212.169 | 350.931 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 157.734 | 196.061 | 353.795 | 0 | 0 |
    | Parakeet (per-body loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 127.432 | 0.000 | 127.432 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 137.016 | 0.000 | 137.016 | 0 | 0 |

### 2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)

![2D 5-Point Jacobi Stencil (2,048 × 2,048, 50 steps)](assets/bench-sci-jacobi-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array slicing) | 1.962 | 3.326 | 0.366 | 0.206 |
| Parakeet (per-cell loop) | 2.115 | 3.212 | 0.317 | 0.190 |
| Parakeet (comprehension) | 2.163 | 2.728 | 0.330 | 0.195 |
| PyTorch (eager) | 8.260 | 265.422 | 0.009 | 0.269 |
| PyTorch (torch.compile) | 1.659 | 6.301 | 0.709 | 0.770 |
| JAX (jit) | 8.939 | 336.300 | 0.106 | 0.380 |
| NumPy (slicing) | — | 536.880 | — | 0.578 |
| Numba (parallel) | — | 5.646 | — | 0.726 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array slicing) | A100 | 165.256 | 192.021 | 357.277 | 0 | 0 |
    | Parakeet (per-cell loop) | A100 | 155.392 | 153.276 | 308.668 | 1 | 0 |
    | Parakeet (comprehension) | A100 | 162.584 | 159.450 | 322.034 | 1 | 0 |
    | Parakeet (array slicing) | 32-core CPU | 196.804 | 0.000 | 196.804 | 0 | 0 |
    | Parakeet (per-cell loop) | 32-core CPU | 183.701 | 0.000 | 183.701 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 187.700 | 0.000 | 187.700 | 0 | 0 |

### Exponential Moving Average Scan (40M float32)

![Exponential Moving Average Scan (40M float32)](assets/bench-sci-ema-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (prefix scan) | 2.178 | 15.879 | 0.302 | 0.008 |
| Parakeet (SciPy lfilter) | 2.174 | 16.926 | 0.317 | 0.126 |
| PyTorch (parallel scan) | 2.100 | 45.078 | 0.080 | 0.040 |
| PyTorch (torch.compile) | 1.826 | 20.768 | 1.588 | 1.488 |
| JAX (associative_scan) | 3.785 | 88.395 | 1.743 | 0.303 |
| SciPy (lfilter) | — | 221.432 | — | 0.222 |
| Numba (1T) | — | 153.663 | — | 0.268 |
| Numba (parallel) | — | 104.215 | — | 1.344 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (prefix scan) | A100 | 93.366 | 201.625 | 294.991 | 0 | 0 |
    | Parakeet (SciPy lfilter) | A100 | 107.640 | 201.938 | 309.578 | 0 | 0 |
    | Parakeet (prefix scan) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (SciPy lfilter) | 32-core CPU | 113.598 | 0.000 | 113.598 | 0 | 0 |

### K-Means Lloyd Step (1M × 32, K = 64)

![K-Means Lloyd Step (1M × 32, K = 64)](assets/bench-sci-kmeans-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array expressions) | 2.870 | 30.122 | 0.696 | 0.292 |
| Parakeet (comprehension) | 2.900 | 30.305 | 0.784 | 0.283 |
| PyTorch (cdist + scatter) | 4.921 | 175.419 | 0.028 | 0.197 |
| PyTorch (torch.compile) | 2.071 | 133.925 | 1.920 | 1.732 |
| JAX (jit) | 4.925 | 42.917 | 0.627 | 0.087 |
| NumPy (matmul + add.at) | — | 691.283 | — | 0.694 |
| Numba (parallel) | — | 50.822 | — | 2.292 |
| scikit-learn (KMeans, 1 iter) | — | 162.159 | — | 0.178 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | A100 | 318.671 | 363.167 | 681.838 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 316.477 | 453.773 | 770.250 | 7 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 259.346 | 0.000 | 259.346 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 249.012 | 0.000 | 249.012 | 0 | 0 |

<!-- end measurements -->

## Nested pooling {#18-nested-csr-log-pooling-and-gradient}

Compute a pooled objective and the gradient of each packed score. NumPy supplies a float64 reference.

[`segmented_normalization.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/segmented_normalization.py)

<!-- measurements segmented_normalization -->

### Nested CSR log pooling and gradient (32,768 groups × 16 features)

![Nested CSR log pooling and gradient (32,768 groups × 16 features)](assets/release/segmented_normalization-nested.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.639 | 1.543 | 1.461 | 1.212 |
| Parakeet (NumPy np.maximum.at + np.add.at) | 10.183 | 15.284 | 0.718 | 0.457 |
| JAX jit (sorted segment reductions) | 1.244 | 34.371 | 0.436 | 0.264 |
| PyTorch (scatter_reduce + autograd) | 1.670 | 37.642 | 0.137 | 0.065 |
| Numba (parallel) | — | 7.780 | — | 1.577 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,159.382 | 272.934 | 1,432.317 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | A100 | 325.987 | 371.463 | 697.449 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,066.620 | 0.000 | 1,066.620 | 0 | 0 |
    | Parakeet (NumPy np.maximum.at + np.add.at) | 32-core CPU | 434.128 | 0.000 | 434.128 | 0 | 0 |

<!-- end measurements -->

## 3D Poisson correction {#19-n-dimensional-causal-wavefronts}

One Gauss-Seidel sweep uses four updated neighbors per cell. A serial
float64 calculation checks the far corner and its directional derivative.

[`wavefront_stencils.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/wavefront_stencils.py)

<!-- measurements wavefront_stencils -->

### Poisson sweep and sensitivity (96 × 128 × 128)

![Poisson sweep and sensitivity (96 × 128 × 128)](assets/release/wavefront_stencils-jvp_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 8.568 | 6.115 | 0.361 | 0.219 |
| Parakeet (nested loop) | 8.934 | 8.656 | 0.390 | 0.324 |
| JAX jit (rolling hyperplane JVP) | 5.671 | 34.694 | 0.257 | 0.135 |
| PyTorch (rolling hyperplane JVP) | 280.347 | 209.264 | 0.281 | 0.212 |
| Numba (parallel wavefront JVP) | — | 7.040 | — | 0.008 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 164.244 | 180.722 | 344.966 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 208.200 | 163.612 | 371.812 | 0 | 0 |
    | Parakeet | 32-core CPU | 209.105 | 0.000 | 209.105 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 310.900 | 0.000 | 310.900 | 0 | 0 |

### 3D Poisson Gauss-Seidel sweep (96 × 128 × 128)

![3D Poisson Gauss-Seidel sweep (96 × 128 × 128)](assets/release/wavefront_stencils-causal_3d.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 4.338 | 4.938 | 1.359 | 1.057 |
| Parakeet (nested loop) | 5.334 | 7.835 | 0.339 | 0.279 |
| JAX jit (rolling hyperplanes) | 5.642 | 11.002 | 0.167 | 0.126 |
| PyTorch (rolling hyperplanes) | 139.885 | 104.373 | 0.249 | 0.112 |
| Numba (parallel wavefront) | — | 3.463 | — | 1.502 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,156.216 | 171.222 | 1,327.438 | 0 | 0 |
    | Parakeet (nested loop) | A100 | 174.293 | 151.053 | 325.346 | 0 | 0 |
    | Parakeet | 32-core CPU | 911.693 | 0.000 | 911.693 | 0 | 0 |
    | Parakeet (nested loop) | 32-core CPU | 268.031 | 0.000 | 268.031 | 0 | 0 |

<!-- end measurements -->

## Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

Native inputs include conversion. Prepacked inputs start as arrays.
Salmon includes startup and file I/O. Isovar starts with host reads and
returns results to the host. OpenVax starts with preconstructed reads.

The [CIGAR benchmark](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/cigar_walk.py)
projects 100k reads onto 32 loci and decodes the overlapping bases on CPU.
A separate timing measures extraction of three BAM tags.

[`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/bio_algorithms.py#L192) · [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/bio_gallery.py#L152) · [`bio_extended.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/bio_extended.py#L85) · [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/patro_longread_rna.py#L329) · [`isovar_assembly.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/examples/isovar_assembly.py#L698) · [`bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/bio_head_to_head.py#L157) · [`isovar_bench.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/isovar_bench.py)

<!-- measurements bio,isovar -->

### Affine-gap Gotoh scores (800 × 128 bp)

![Affine-gap Gotoh scores (800 × 128 bp)](assets/bench-bio-gotoh-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (score-only) | 10.265 | 1.246 | 0.471 | 0.261 |
| Parakeet (full traceback) | 52.259 | 2.372 | 0.874 | 0.401 |
| Parakeet (Biotite sequences to score) | 19.930 | 8.517 | 0.546 | 0.368 |
| CuPy RawKernel (Gotoh affine DP) | 5.016 | — | 0.103 | — |
| Biopython (C PairwiseAligner) | — | 53.277 | — | 0.054 |
| Biotite (Cython align_optimal) | — | 89.393 | — | 0.090 |
| parasail (C SIMD) | — | 38.523 | — | 0.039 |
| Numba (parallel) | — | 1.219 | — | 1.020 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (score-only) | A100 | 277.219 | 176.147 | 453.365 | 0 | 0 |
    | Parakeet (full traceback) | A100 | 580.619 | 230.982 | 811.601 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | A100 | 331.882 | 184.988 | 516.870 | 0 | 0 |
    | Parakeet (score-only) | 32-core CPU | 255.282 | 0.000 | 255.282 | 0 | 0 |
    | Parakeet (full traceback) | 32-core CPU | 393.604 | 0.000 | 393.604 | 0 | 0 |
    | Parakeet (Biotite sequences to score) | 32-core CPU | 355.881 | 0.000 | 355.881 | 0 | 0 |

### Edit distance (4k × 256 bp)

![Edit distance (4k × 256 bp)](assets/release/bio-edit_distance_1000x256.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (Myers 64-bit) | 0.700 | 0.774 | 0.564 | 1.744 |
| Parakeet (naive DP) | 25.452 | 10.249 | 0.332 | 0.153 |
| Parakeet (list[str] to result) | 3.774 | 2.260 | 0.580 | 0.248 |
| Parakeet (pandas Arrow strings to result) | 2.765 | 1.040 | 0.277 | 0.184 |
| CuPy RawKernel (Myers 64-bit) | 0.260 | — | 0.157 | — |
| edlib (C++ Myers) | — | 24.975 | — | 0.025 |
| rapidfuzz (C++ SIMD) | — | 19.139 | — | 0.019 |
| Numba (parallel) | — | 0.484 | — | 1.569 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (Myers 64-bit) | A100 | 202.569 | 189.409 | 391.979 | 0 | 0 |
    | Parakeet (naive DP) | A100 | 169.258 | 131.418 | 300.676 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 358.949 | 207.934 | 566.883 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | A100 | 263.218 | 1.424 | 264.642 | 2 | 0 |
    | Parakeet (Myers 64-bit) | 32-core CPU | 1,598.845 | 0.000 | 1,598.845 | 0 | 0 |
    | Parakeet (naive DP) | 32-core CPU | 137.222 | 0.000 | 137.222 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 241.958 | 0.000 | 241.958 | 0 | 0 |
    | Parakeet (pandas Arrow strings to result) | 32-core CPU | 179.657 | 0.000 | 179.657 | 0 | 0 |

### 2,048-bit Tanimoto 1-NN (512 × 32,768)

![2,048-bit Tanimoto 1-NN (512 × 32,768)](assets/bench-bio-tanimoto-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (tiled) | 0.856 | 3.636 | 0.737 | 0.300 |
| Parakeet (NumPy bitwise_count) | 1.419 | 5.248 | 1.490 | 0.290 |
| PyTorch (float32) | 5.492 | 61.079 | 0.138 | 0.065 |
| PyTorch (torch.compile float32) | 5.001 | 34.289 | 3.381 | 2.354 |
| JAX (jit float32) | 0.984 | 68.636 | 1.552 | 0.138 |
| RDKit (C++ BulkTanimoto) | — | 2,190.018 | — | 2.192 |
| Numba (parallel) | — | 6.829 | — | 0.912 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (tiled) | A100 | 158.799 | 570.462 | 729.262 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 170.655 | 1,307.830 | 1,478.485 | 0 | 0 |
    | Parakeet (tiled) | 32-core CPU | 293.369 | 0.000 | 293.369 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 278.690 | 0.000 | 278.690 | 0 | 0 |

### Batched Kabsch 3D RMSD (16k × 128 CA)

![Batched Kabsch 3D RMSD (16k × 128 CA)](assets/release/bio-kabsch_rmsd_2000x128.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-structure map) | 2.072 | 2.055 | 3.060 | 1.703 |
| Parakeet (comprehension) | 3.740 | 2.427 | 3.295 | 0.696 |
| Parakeet (Biotite atoms to result) | 8.428 | 2.948 | 3.070 | 0.651 |
| PyTorch (batched SVD) | 11.206 | 212.244 | 0.893 | 0.099 |
| JAX (jit batched SVD) | 9.527 | 20.406 | 0.883 | 0.148 |
| NumPy (batched SVD) | — | 230.362 | — | 0.230 |
| Biotite (batched f32) | — | 217.564 | — | 0.219 |
| Numba (parallel) | — | 12.021 | — | 3.357 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-structure map) | A100 | 393.542 | 2,654.201 | 3,047.743 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 407.632 | 2,873.448 | 3,281.080 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 395.722 | 2,638.460 | 3,034.182 | 0 | 0 |
    | Parakeet (per-structure map) | 32-core CPU | 1,697.802 | 0.000 | 1,697.802 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 690.594 | 0.000 | 690.594 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 645.855 | 0.000 | 645.855 | 0 | 0 |

### 6-channel BAM pileup (8M reads)

![6-channel BAM pileup (8M reads)](assets/bench-bio-pileup-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel pileup) | 1.145 | 12.260 | 0.381 | 0.170 |
| Parakeet (NumPy np.add.at) | 0.723 | 25.519 | 0.256 | 0.166 |
| PyTorch (scatter_add) | 0.898 | 85.214 | 0.007 | 0.089 |
| JAX (jit scatter) | 0.904 | 91.185 | 0.069 | 0.127 |
| NumPy (6× bincount) | — | 277.601 | — | 0.280 |
| Numba (1T) | — | 86.824 | — | 0.292 |
| Numba (parallel) | — | 40.980 | — | 1.831 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel pileup) | A100 | 173.562 | 198.336 | 371.898 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 118.196 | 130.535 | 248.731 | 1 | 0 |
    | Parakeet (parallel pileup) | 32-core CPU | 148.898 | 0.000 | 148.898 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 135.166 | 0.000 | 135.166 | 0 | 0 |

### Backbone Ramachandran dihedrals (2k × 256)

![Backbone Ramachandran dihedrals (2k × 256)](assets/bench-bio-ramachandran-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (per-chain loop) | 0.128 | 1.169 | 0.315 | 0.155 |
| Parakeet (comprehension) | 0.151 | 1.499 | 0.435 | 0.190 |
| Parakeet (array expressions) | 0.969 | 2.524 | 1.180 | 1.157 |
| Parakeet (Biotite atoms to result) | 7.698 | 3.260 | 1.959 | 0.972 |
| PyTorch (vectorized) | 0.765 | 239.564 | 0.007 | 0.259 |
| PyTorch (torch.compile) | 0.254 | 1.579 | 1.929 | 1.636 |
| JAX (jit) | 0.748 | 19.764 | 0.351 | 0.103 |
| NumPy (broadcast) | — | 190.298 | — | 0.202 |
| Biotite (dihedral) | — | 167.595 | — | 0.173 |
| Numba (parallel) | — | 1.410 | — | 0.802 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (per-chain loop) | A100 | 181.226 | 125.586 | 306.812 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 268.838 | 157.724 | 426.563 | 0 | 0 |
    | Parakeet (array expressions) | A100 | 788.925 | 373.196 | 1,162.121 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 1,389.125 | 542.708 | 1,931.833 | 0 | 0 |
    | Parakeet (per-chain loop) | 32-core CPU | 149.051 | 0.000 | 149.051 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 184.968 | 0.000 | 184.968 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 1,146.318 | 0.000 | 1,146.318 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 962.542 | 0.000 | 962.542 | 0 | 0 |

### C-alpha contact map (8,192 atoms, d < 8 Å)

![C-alpha contact map (8,192 atoms, d < 8 Å)](assets/bench-bio-contact-gpu-cpu.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (cell list) | 2.465 | 0.837 | 1.478 | 0.324 |
| Parakeet (comprehension) | 3.333 | 2.668 | 0.327 | 0.113 |
| Parakeet (pair filter) | 3.208 | 5.138 | 0.438 | 0.107 |
| Parakeet (Biotite atoms to result) | 6.806 | 4.741 | 0.352 | 0.132 |
| PyTorch (cdist + nonzero) | 3.514 | 153.864 | 0.041 | 0.159 |
| JAX (jit pairwise + nonzero) | 24.078 | 867.120 | 1.254 | 0.896 |
| SciPy (cKDTree.query_pairs) | — | 9.860 | — | 0.012 |
| Biotite (CellList) | — | 27.986 | — | 0.032 |
| Numba (parallel O(N^2)) | — | 16.438 | — | 1.004 |
| SciPy (cdist full matrix) | — | 424.047 | — | 0.440 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (cell list) | A100 | 501.916 | 959.244 | 1,461.161 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 158.811 | 158.644 | 317.455 | 1 | 0 |
    | Parakeet (pair filter) | A100 | 176.651 | 250.732 | 427.383 | 2 | 0 |
    | Parakeet (Biotite atoms to result) | A100 | 178.358 | 161.164 | 339.521 | 2 | 0 |
    | Parakeet (cell list) | 32-core CPU | 318.773 | 0.000 | 318.773 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 106.993 | 0.000 | 106.993 | 0 | 0 |
    | Parakeet (pair filter) | 32-core CPU | 97.931 | 0.000 | 97.931 | 0 | 0 |
    | Parakeet (Biotite atoms to result) | 32-core CPU | 118.661 | 0.000 | 118.661 | 0 | 0 |

### FASTQ Q25 filter + canonical 21-mers (10k reads)

![FASTQ Q25 filter + canonical 21-mers (10k reads)](assets/release/bio-fastq_kmers_10k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling hash) | 1.877 | 2.934 | 0.349 | 0.141 |
| Parakeet (read comprehension) | 2.811 | 3.684 | 0.502 | 0.162 |
| Parakeet (FASTQ text pairs to result) | 8.030 | 8.605 | 0.340 | 0.146 |
| CuPy RawKernel (rolling 21-mer) | 0.674 | — | 1.215 | — |
| Numba (parallel rolling) | — | 91.551 | — | 3.228 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling hash) | A100 | 173.720 | 168.141 | 341.861 | 2 | 0 |
    | Parakeet (read comprehension) | A100 | 221.837 | 271.070 | 492.906 | 3 | 0 |
    | Parakeet (FASTQ text pairs to result) | A100 | 194.110 | 131.314 | 325.425 | 3 | 0 |
    | Parakeet (rolling hash) | 32-core CPU | 133.736 | 0.000 | 133.736 | 0 | 0 |
    | Parakeet (read comprehension) | 32-core CPU | 153.894 | 0.000 | 153.894 | 0 | 0 |
    | Parakeet (FASTQ text pairs to result) | 32-core CPU | 134.109 | 0.000 | 134.109 | 0 | 0 |

### SSHash + delta-map long-read RNA

![SSHash + delta-map long-read RNA](assets/bench-bio-rna-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (packed input to result) | 6.466 | 0.419 | 0.817 | 0.358 |
| Parakeet (list[str] to result) | 8.286 | 1.484 | 0.238 | 0.162 |
| CuPy RawKernel (unitig scoring) | 3.284 | — | 0.224 | — |
| Numba (same unitig scoring, parallel) | — | 11.994 | — | 0.012 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (packed input to result) | A100 | 450.168 | 342.711 | 792.879 | 0 | 0 |
    | Parakeet (list[str] to result) | A100 | 99.608 | 123.030 | 222.638 | 0 | 0 |
    | Parakeet (packed input to result) | 32-core CPU | 351.578 | 0.000 | 351.578 | 0 | 0 |
    | Parakeet (list[str] to result) | 32-core CPU | 157.130 | 0.000 | 157.130 | 0 | 0 |

### RNA-seq transcript quantification (100k reads × 120 isoforms)

![RNA-seq transcript quantification (100k reads × 120 isoforms)](assets/release/bio-rnaseq_quant_100k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (rolling EC + EM) | 9.415 | 3.302 | 0.833 | 0.404 |
| Parakeet (k-mer + EM) | 13.559 | 19.406 | 0.686 | 0.387 |
| Parakeet (list[str] to abundance) | 28.500 | 15.689 | 0.864 | 0.479 |
| CuPy RawKernel (rolling EC + EM) | 4.732 | — | 1.162 | — |
| Numba (parallel EC + EM) | — | 9.784 | — | 3.880 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (rolling EC + EM) | A100 | 582.590 | 223.025 | 805.615 | 2 | 0 |
    | Parakeet (k-mer + EM) | A100 | 436.505 | 171.286 | 607.791 | 3 | 0 |
    | Parakeet (list[str] to abundance) | A100 | 630.395 | 181.062 | 811.457 | 10 | 0 |
    | Parakeet (rolling EC + EM) | 32-core CPU | 396.130 | 0.000 | 396.130 | 0 | 0 |
    | Parakeet (k-mer + EM) | 32-core CPU | 363.640 | 0.000 | 363.640 | 0 | 0 |
    | Parakeet (list[str] to abundance) | 32-core CPU | 454.582 | 0.000 | 454.582 | 0 | 0 |

### Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)

![Isovar RNA-seq Variant Assembly & Translation (2k loci, 100k reads)](assets/bench-bio-isovar-cpu32.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (staged pipeline) | 29.897 | 1.471 | 3.425 | 1.966 |
| Parakeet (joint pipeline) | 21.427 | 1.257 | 1.585 | 1.368 |
| CuPy RawKernel (partition + assemble + translate) | 8.612 | — | 0.427 | — |
| Numba (parallel, 32T) | — | 42.013 | — | 9.841 |
| isovar (openvax Python) | — | 8,383.573 | — | 8.301 |
| Python (pure reference) | — | 1,880.248 | — | 1.875 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (staged pipeline) | A100 | 2,157.914 | 814.389 | 2,972.303 | 0 | 0 |
    | Parakeet (joint pipeline) | A100 | 1,020.196 | 508.600 | 1,528.796 | 3 | 0 |
    | Parakeet (staged pipeline) | 32-core CPU | 1,809.596 | 0.000 | 1,809.596 | 0 | 0 |
    | Parakeet (joint pipeline) | 32-core CPU | 1,355.959 | 0.000 | 1,355.959 | 0 | 0 |

### Project and decode 100k reads at 32 loci

![Project and decode 100k reads at 32 loci](assets/release/cigar_walk-projection.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore, 32T) | 3.099 | 2.154 |
| Parakeet (c, 1T) | 27.757 | 1.297 |
| Numba (parallel, 32T) | 41.656 | 7.953 |
| Numba (1T) | 21.345 | 2.792 |
| Pure Python | 1,389.036 | 1.408 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (multicore, 32T) | 32-core CPU | 1,976.593 | 0.000 | 1,976.593 | 0 | 0 |
    | Parakeet (c, 1T) | 32-core CPU | 1,231.366 | 0.000 | 1,231.366 | 0 | 0 |

### Extract three BAM tags from 100k reads

![Extract three BAM tags from 100k reads](assets/release/cigar_walk-tags.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (multicore, 32T) | 0.842 | 0.679 |
| Parakeet (c, 1T) | 4.346 | 0.620 |
| Numba (parallel, 32T) | 23.966 | 2.843 |
| Numba (1T) | 3.217 | 1.169 |
| Pure Python | 184.318 | 0.186 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (multicore, 32T) | 32-core CPU | 662.516 | 0.000 | 662.516 | 0 | 0 |
    | Parakeet (c, 1T) | 32-core CPU | 601.148 | 0.000 | 601.148 | 0 | 0 |

<!-- end measurements -->

## Packed sequences {#21-sub-byte-sequence-indexing}

Extract 524k windows of 32 bases from a two-bit reference. Each window
can start within a byte. Check every decoded base in read order.

[`packed_sequences.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/packed_sequences.py)

<!-- measurements packed_sequences -->

### Extract 524,288 32-base windows from a two-bit reference

![Extract 524,288 32-base windows from a two-bit reference](assets/release/packed_sequences-gather2.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.279 | 1.117 | 1.171 | 0.947 |
| Parakeet (plain indexing) | 0.278 | 1.108 | 0.139 | 0.085 |
| Parakeet (comprehension) | 0.292 | 1.106 | 0.085 | 0.085 |
| JAX jit (packed gather) | 0.210 | 4.179 | 0.101 | 0.059 |
| PyTorch (packed gather) | 1.583 | 89.422 | 0.090 | 0.095 |
| PyTorch (torch.compile) | 0.116 | 1.168 | 3.071 | 2.039 |
| Numba (parallel) | — | 0.906 | — | 0.504 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,085.658 | 59.989 | 1,145.648 | 0 | 0 |
    | Parakeet (plain indexing) | A100 | 83.331 | 52.026 | 135.357 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 81.441 | 0.317 | 81.758 | 1 | 0 |
    | Parakeet | 32-core CPU | 800.926 | 0.000 | 800.926 | 0 | 0 |
    | Parakeet (plain indexing) | 32-core CPU | 81.214 | 0.000 | 81.214 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 81.355 | 0.000 | 81.355 | 0 | 0 |

<!-- end measurements -->

## Sparse products and alignment coverage {#24-sparse-products-and-alignment-coverage}

Normalize sparse rows and multiply by 64 feature columns, or count aligned
bases after filtering reads. Arrow timings include validation and transfer.

[`columnar_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/columnar_inputs.py)

<!-- measurements columnar_inputs -->

### Row-normalized sparse product (131,072 rows × 64 features)

![Row-normalized sparse product (131,072 rows × 64 features)](assets/release/columnar_inputs-sparse.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident CSR) | 2.697 | 4.271 | 0.418 | 0.174 |
| Parakeet (CSR comprehension) | 13.955 | 16.616 | 0.551 | 0.176 |
| CuPy sparse | 6.234 | — | 0.891 | — |
| PyTorch (sparse CSR) | 1.249 | 9.324 | 0.080 | 0.014 |
| JAX (jit segment_sum) | 11.401 | 325.443 | 0.131 | 0.321 |
| SciPy sparse | — | 348.231 | — | 0.350 |
| Numba (parallel) | — | 4.614 | — | 1.124 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident CSR) | A100 | 251.450 | 156.708 | 408.158 | 0 | 0 |
    | Parakeet (CSR comprehension) | A100 | 284.776 | 243.292 | 528.068 | 0 | 0 |
    | Parakeet (resident CSR) | 32-core CPU | 165.972 | 0.000 | 165.972 | 0 | 0 |
    | Parakeet (CSR comprehension) | 32-core CPU | 154.791 | 0.000 | 154.791 | 0 | 0 |

### Aligned-base coverage (262,144 records × 524,288 positions)

![Aligned-base coverage (262,144 records × 524,288 positions)](assets/release/columnar_inputs-coverage.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (resident columns) | 1.983 | 3.540 | 0.404 | 0.202 |
| Parakeet (NumPy arrays) | 3.038 | 1.901 | 0.822 | 0.298 |
| CuPy | 4.184 | — | 1.840 | — |
| Parakeet (Arrow batch to result) | 27.055 | 16.917 | 0.029 | 0.025 |
| PyTorch (eager) | 1.166 | 5.117 | 0.115 | 0.011 |
| JAX (jit) | 0.414 | 10.952 | 0.394 | 0.173 |
| NumPy | — | 23.076 | — | 0.032 |
| Numba (parallel) | — | 13.280 | — | 1.383 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (resident columns) | A100 | 168.592 | 225.578 | 394.170 | 1 | 0 |
    | Parakeet (NumPy arrays) | A100 | 458.958 | 344.369 | 803.328 | 0 | 0 |
    | Parakeet (Arrow batch to result) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (resident columns) | 32-core CPU | 193.570 | 0.000 | 193.570 | 0 | 0 |
    | Parakeet (NumPy arrays) | 32-core CPU | 289.749 | 0.000 | 289.749 | 0 | 0 |
    | Parakeet (Arrow batch to result) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Molecular workloads {#26-periodic-atomistic-and-molecular-workloads}

Find periodic neighbors in an argon lattice, then differentiate energies
on a fixed neighbor list. Fingerprint search runs separately on resident
data and on SMILES strings.

[`atomistic_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/atomistic_inputs.py)

<!-- measurements atomistic_inputs -->

### Periodic neighbors (4,096 atoms)

![Periodic neighbors (4,096 atoms)](assets/release/atomistic_inputs-neighbors.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 3.261 | 8.798 | 2.307 | 1.397 |
| CuPy | 6.327 | — | 1.913 | — |
| PyTorch (eager) | 6.317 | 287.778 | 0.186 | 0.302 |
| JAX (jit) | 8.471 | 306.099 | 2.152 | 0.845 |
| NumPy | — | 1,112.954 | — | 1.124 |
| Numba (parallel) | — | 5.826 | — | 1.691 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,696.247 | 569.812 | 2,266.059 | 0 | 0 |
    | Parakeet | 32-core CPU | 1,236.498 | 0.000 | 1,236.498 | 0 | 0 |

### Pair energy and coordinate gradient

![Pair energy and coordinate gradient](assets/release/atomistic_inputs-gradient.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.433 | 0.527 | 1.817 | 0.237 |
| Parakeet (NumPy + value_and_grad) | 0.433 | 0.528 | 0.226 | 0.240 |
| CuPy | 0.583 | — | 1.122 | — |
| PyTorch (autograd) | 1.097 | 2.479 | 0.115 | 0.006 |
| JAX (jit value_and_grad) | 0.170 | 1.418 | 0.224 | 0.121 |
| NumPy | — | 12.284 | — | 0.013 |
| Numba (parallel) | — | 0.062 | — | 1.376 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,441.246 | 366.716 | 1,807.962 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | A100 | 216.391 | 1.681 | 218.073 | 6 | 0 |
    | Parakeet | 32-core CPU | 231.072 | 0.000 | 231.072 | 0 | 0 |
    | Parakeet (NumPy + value_and_grad) | 32-core CPU | 236.144 | 0.000 | 236.144 | 0 | 0 |

### Gaussian-weighted direction sums

![Gaussian-weighted direction sums](assets/release/atomistic_inputs-moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.219 | 0.425 | 0.337 | 0.191 |
| Parakeet (NumPy np.add.at) | 0.221 | 0.521 | 0.279 | 0.174 |
| CuPy | 0.338 | — | 0.346 | — |
| PyTorch (eager) | 0.255 | 1.105 | 0.011 | 0.001 |
| PyTorch (torch.compile) | 0.078 | 0.113 | 3.983 | 2.243 |
| JAX (jit) | 0.117 | 1.223 | 0.095 | 0.047 |
| NumPy | — | 7.946 | — | 0.009 |
| Numba (parallel) | — | 0.062 | — | 0.631 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 178.804 | 149.743 | 328.547 | 2 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 151.598 | 119.850 | 271.449 | 3 | 0 |
    | Parakeet | 32-core CPU | 186.615 | 0.000 | 186.615 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 169.865 | 0.000 | 169.865 | 0 | 0 |

### Angular energy and coordinate gradient

![Angular energy and coordinate gradient](assets/release/atomistic_inputs-angular.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.477 | 1.110 | 0.579 | 0.363 |
| Parakeet (NumPy np.add.at + value_and_grad) | 0.482 | 1.255 | 0.538 | 0.371 |
| CuPy | 0.989 | — | 0.002 | — |
| PyTorch (autograd) | 1.438 | 3.608 | 0.003 | 0.005 |
| JAX (jit value_and_grad) | 0.188 | 2.696 | 0.192 | 0.078 |
| NumPy | — | 22.623 | — | 0.026 |
| Numba (parallel) | — | 0.176 | — | 1.100 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 313.742 | 254.745 | 568.488 | 2 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | A100 | 284.472 | 243.041 | 527.513 | 6 | 0 |
    | Parakeet | 32-core CPU | 357.374 | 0.000 | 357.374 | 0 | 0 |
    | Parakeet (NumPy np.add.at + value_and_grad) | 32-core CPU | 364.657 | 0.000 | 364.657 | 0 | 0 |

### Graph message passing (8,192 mols × 64 features)

![Graph message passing (8,192 mols × 64 features)](assets/release/atomistic_inputs-messages.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.229 | 4.644 | 0.372 | 0.137 |
| Parakeet (NumPy np.add.at) | 0.321 | 1.491 | 0.244 | 0.132 |
| CuPy | 0.181 | — | 0.347 | — |
| PyTorch (eager) | 0.140 | 0.830 | 0.002 | 0.002 |
| PyTorch (torch.compile) | 0.121 | 1.055 | 0.721 | 0.719 |
| JAX (jit) | 0.230 | 1.734 | 1.712 | 0.055 |
| NumPy | — | 40.924 | — | 0.046 |
| Numba (parallel) | — | 59.675 | — | 2.612 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 141.186 | 136.479 | 277.665 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | A100 | 128.352 | 107.915 | 236.267 | 1 | 0 |
    | Parakeet | 32-core CPU | 127.056 | 0.000 | 127.056 | 0 | 0 |
    | Parakeet (NumPy np.add.at) | 32-core CPU | 127.477 | 0.000 | 127.477 | 0 | 0 |

### Resident fingerprint query (65,536 molecules)

![Resident fingerprint query (65,536 molecules)](assets/release/atomistic_inputs-resident.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.110 | 0.117 | 0.197 | 0.095 |
| Parakeet (NumPy bitwise_count) | 0.110 | 0.120 | 0.199 | 0.091 |
| RDKit bulk (CPU) | 9.064 | 6.111 | 0.010 | 0.007 |
| PyTorch (LUT popcount) | 1.374 | 65.157 | 0.028 | 0.062 |
| PyTorch (torch.compile) | 0.106 | 3.237 | 0.887 | 0.954 |
| JAX (jit popcount) | 0.135 | 0.168 | 0.072 | 0.054 |
| Numba (parallel) | — | 0.032 | — | 0.528 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 88.236 | 103.478 | 191.714 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | A100 | 90.777 | 103.739 | 194.516 | 0 | 0 |
    | Parakeet | 32-core CPU | 91.344 | 0.000 | 91.344 | 0 | 0 |
    | Parakeet (NumPy bitwise_count) | 32-core CPU | 88.624 | 0.000 | 88.624 | 0 | 0 |

### SMILES to fingerprint similarities (1,024 molecules)

![SMILES to fingerprint similarities (1,024 molecules)](assets/release/atomistic_inputs-ingest.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 48.032 | 30.180 | 0.110 | 0.031 |
| RDKit parse and bulk (CPU) | 30.115 | 19.366 | 0.031 | 0.019 |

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

[`pandas.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/parakeet/pandas.py) · [`pandas_suite.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/pandas_suite.py#L288)

<!-- measurements pandas -->

### Salary statistics by department (5M rows, 64 groups)

![Salary statistics by department (5M rows, 64 groups)](assets/release/pandas-groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (array scatter) | 0.494 | 2.100 | 0.478 | 1.006 |
| Parakeet (pandas, dense keys) | 0.662 | 2.155 | 0.421 | 0.334 |
| Parakeet (SeriesGroupBy .agg) | 0.670 | 2.180 | 0.167 | 0.224 |
| Parakeet (pandas, dynamic keys) | 2.293 | 4.012 | 0.760 | 0.404 |
| Parakeet (direct pd.DataFrame) | 21.559 | 5.197 | 0.413 | 0.266 |
| cuDF (GPU) | 9.722 | — | 0.120 | — |
| pandas (eager) | — | 146.261 | — | 0.152 |
| Polars | — | 19.800 | — | 0.039 |
| DuckDB | — | 6.488 | — | 0.012 |
| Numba (parallel) | — | 17.991 | — | 1.869 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array scatter) | A100 | 198.337 | 252.629 | 450.966 | 0 | 0 |
    | Parakeet (pandas, dense keys) | A100 | 160.217 | 253.760 | 413.977 | 2 | 0 |
    | Parakeet (SeriesGroupBy .agg) | A100 | 157.181 | 1.585 | 158.766 | 6 | 0 |
    | Parakeet (pandas, dynamic keys) | A100 | 359.507 | 382.904 | 742.411 | 2 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 370.556 | 5.370 | 375.926 | 22 | 0 |
    | Parakeet (array scatter) | 32-core CPU | 861.126 | 0.000 | 861.126 | 0 | 0 |
    | Parakeet (pandas, dense keys) | 32-core CPU | 327.921 | 0.000 | 327.921 | 0 | 0 |
    | Parakeet (SeriesGroupBy .agg) | 32-core CPU | 213.368 | 0.000 | 213.368 | 0 | 0 |
    | Parakeet (pandas, dynamic keys) | 32-core CPU | 394.635 | 0.000 | 394.635 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 256.622 | 0.000 | 256.622 | 0 | 0 |

### Multi-Key GroupBy (5M rows, 512 groups)

![Multi-Key GroupBy (5M rows, 512 groups)](assets/release/pandas-multikey_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.653 | 9.203 | 1.865 | 1.504 |
| Parakeet (direct pd.DataFrame) | 29.994 | 9.314 | 1.339 | 0.010 |
| cuDF (GPU) | 8.640 | — | 0.017 | — |
| pandas (eager) | — | 205.112 | — | 0.212 |
| Polars | — | 23.133 | — | 0.025 |
| DuckDB | — | 6.208 | — | 0.009 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,481.940 | 351.550 | 1,833.490 | 13 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 1,275.116 | 7.305 | 1,282.421 | 30 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 1,481.603 | 0.000 | 1,481.603 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Left Join + Sort + Top-50 (2M rows, string col)

![Left Join + Sort + Top-50 (2M rows, string col)](assets/release/pandas-join_topk_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.509 | 3.364 | 0.793 | 0.319 |
| Parakeet (direct pd.DataFrame) | 12.618 | 5.091 | 0.473 | 0.297 |
| cuDF (GPU) | 17.509 | — | 0.053 | — |
| pandas (eager) | — | 62.421 | — | 0.068 |
| Polars | — | 23.788 | — | 0.048 |
| DuckDB | — | 6.241 | — | 0.008 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 436.959 | 334.412 | 771.371 | 3 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 436.855 | 5.191 | 442.046 | 25 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 307.836 | 0.000 | 307.836 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 284.851 | 0.000 | 284.851 | 0 | 0 |

### merge_asof Backward Join (2M × 2M)

![merge_asof Backward Join (2M × 2M)](assets/release/pandas-merge_asof_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.329 | 4.058 | 0.192 | 0.134 |
| Parakeet (direct pd.DataFrame) | 22.387 | 5.182 | 0.153 | 0.005 |
| pandas (eager) | — | 41.846 | — | 0.049 |
| Polars | — | 21.377 | — | 0.029 |
| DuckDB | — | 34.611 | — | 0.067 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 102.103 | 83.058 | 185.161 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 102.911 | 0.512 | 103.422 | 2 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 125.464 | 0.000 | 125.464 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Time-Series Rolling + EWM + Returns (5M rows)

![Time-Series Rolling + EWM + Returns (5M rows)](assets/release/pandas-timeseries_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.929 | 3.473 | 0.943 | 0.553 |
| Parakeet (direct pd.Series) | 34.538 | 3.829 | 0.669 | 0.538 |
| cuDF (GPU) | 10.024 | — | 0.075 | — |
| pandas (eager) | — | 205.347 | — | 0.216 |
| Polars | — | 105.389 | — | 0.137 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 556.956 | 370.987 | 927.943 | 0 | 0 |
    | Parakeet (direct pd.Series) | A100 | 549.845 | 4.527 | 554.372 | 11 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 541.733 | 0.000 | 541.733 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 528.547 | 0.000 | 528.547 | 0 | 0 |

### EWM(span=19) Mean/Std + Expanding (5M rows)

![EWM(span=19) Mean/Std + Expanding (5M rows)](assets/release/pandas-ewm_expanding_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.009 | 10.663 | 1.141 | 0.489 |
| Parakeet (direct pd.Series) | 43.584 | 9.159 | 0.727 | 0.484 |
| cuDF (GPU) | 18.643 | — | 4.442 | — |
| pandas (eager) | — | 341.496 | — | 0.345 |
| Polars | — | 67.882 | — | 0.079 |
| Numba (1T) | — | 80.141 | — | 0.412 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 561.609 | 558.742 | 1,120.351 | 5 | 0 |
    | Parakeet (direct pd.Series) | A100 | 570.160 | 5.892 | 576.053 | 12 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 470.900 | 0.000 | 470.900 | 0 | 0 |
    | Parakeet (direct pd.Series) | 32-core CPU | 465.877 | 0.000 | 465.877 | 0 | 0 |

### String .str Pipeline (1M rows, 4 ops)

![String .str Pipeline (1M rows, 4 ops)](assets/release/pandas-string_ops_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.456 | 1.250 | 0.241 | 0.109 |
| Parakeet (direct pd.Series Arrow) | 10.720 | 1.510 | 0.145 | 0.092 |
| cuDF (GPU) | 2.392 | — | 0.008 | — |
| pandas (eager, object str) | — | 91.355 | — | 0.092 |
| pandas (eager, pyarrow str) | — | 91.115 | — | 0.100 |
| Polars | — | 102.895 | — | 0.113 |
| PyArrow (compute) | — | 83.751 | — | 0.086 |
| DuckDB | — | 81.635 | — | 0.083 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 118.643 | 115.913 | 234.556 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | A100 | 126.046 | 0.811 | 126.857 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 104.481 | 0.000 | 104.481 | 0 | 0 |
    | Parakeet (direct pd.Series Arrow) | 32-core CPU | 87.266 | 0.000 | 87.266 | 0 | 0 |

### Clean + Clip + Between + Rank (2M rows, 10% nulls)

![Clean + Clip + Between + Rank (2M rows, 10% nulls)](assets/release/pandas-clean_rank_200k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 2.725 | 10.045 | 0.546 | 0.178 |
| Parakeet (direct pd.Series Float64) | 20.112 | 14.695 | 0.244 | 0.143 |
| cuDF (GPU) | 8.653 | — | 0.020 | — |
| pandas (eager) | — | 306.426 | — | 0.306 |
| Polars | — | 69.674 | — | 0.092 |
| DuckDB | — | 117.610 | — | 0.143 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 195.167 | 339.931 | 535.099 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | A100 | 197.425 | 2.525 | 199.949 | 8 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 161.496 | 0.000 | 161.496 | 0 | 0 |
    | Parakeet (direct pd.Series Float64) | 32-core CPU | 122.346 | 0.000 | 122.346 | 0 | 0 |

### cut Binning + GroupBy (5M rows, 10 bins)

![cut Binning + GroupBy (5M rows, 10 bins)](assets/release/pandas-cut_groupby_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.610 | 8.269 | 0.352 | 0.150 |
| Parakeet (direct pd.DataFrame) | 18.645 | 9.044 | 0.214 | 0.145 |
| cuDF (GPU) | 11.967 | — | 0.603 | — |
| pandas (eager) | — | 225.244 | — | 0.230 |
| Polars | — | 273.400 | — | 0.286 |
| DuckDB | — | 11.725 | — | 0.014 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 185.894 | 158.638 | 344.532 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | A100 | 186.710 | 0.933 | 187.642 | 3 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 138.652 | 0.000 | 138.652 | 0 | 0 |
    | Parakeet (direct pd.DataFrame) | 32-core CPU | 133.311 | 0.000 | 133.311 | 0 | 0 |

### Portfolio valuation (20M positions)

![Portfolio valuation (20M positions)](assets/release/pandas-record_portfolio_500k.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet ([`@par.record`](api.md#parakeet.record) class) | 0.481 | 3.438 | 0.190 | 0.129 |
| Parakeet (Python @dataclass) | 0.481 | 3.453 | 0.095 | 0.123 |
| PyTorch (eager) | 2.716 | 107.567 | 0.047 | 0.104 |
| PyTorch (torch.compile) | 0.405 | 3.630 | 3.537 | 2.049 |
| JAX (jit) | 0.549 | 6.783 | 0.450 | 0.045 |
| Python class + NumPy (eager) | — | 336.571 | — | 0.347 |
| Numba (parallel) | — | 8.028 | — | 0.382 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | A100 | 89.018 | 95.178 | 184.195 | 0 | 0 |
    | Parakeet (Python @dataclass) | A100 | 87.985 | 0.450 | 88.435 | 1 | 0 |
    | Parakeet ([`@par.record`](api.md#parakeet.record) class) | 32-core CPU | 119.153 | 0.000 | 119.153 | 0 | 0 |
    | Parakeet (Python @dataclass) | 32-core CPU | 116.111 | 0.000 | 116.111 | 0 | 0 |

### Idiomatic GC-Content (200M DNA bases)

![Idiomatic GC-Content (200M DNA bases)](assets/release/pandas-gc_content_10m.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (set comprehension) | 0.878 | 7.986 | 0.169 | 0.100 |
| Parakeet (Alphabet LUT) | 0.899 | 4.981 | 0.153 | 0.124 |
| Parakeet (loop) | 0.410 | 2.372 | 0.179 | 0.113 |
| PyTorch (eager) | 3.752 | 175.027 | 0.059 | 0.173 |
| PyTorch (torch.compile) | 0.385 | 37.832 | 0.418 | 0.785 |
| JAX (jit) | 0.370 | 191.463 | 0.254 | 0.163 |
| NumPy (broadcast) | — | 227.455 | — | 0.233 |
| Numba (parallel) | — | 1.800 | — | 0.353 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (set comprehension) | A100 | 81.931 | 81.285 | 163.216 | 0 | 0 |
    | Parakeet (Alphabet LUT) | A100 | 72.608 | 76.924 | 149.532 | 0 | 0 |
    | Parakeet (loop) | A100 | 84.834 | 89.495 | 174.329 | 0 | 0 |
    | Parakeet (set comprehension) | 32-core CPU | 88.105 | 0.000 | 88.105 | 0 | 0 |
    | Parakeet (Alphabet LUT) | 32-core CPU | 118.380 | 0.000 | 118.380 | 0 | 0 |
    | Parakeet (loop) | 32-core CPU | 108.517 | 0.000 | 108.517 | 0 | 0 |

### Outer alignment of shuffled Series (65,536 rows per side)

![Outer alignment of shuffled Series (65,536 rows per side)](assets/release/pandas-index_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 3.405 | 0.968 | 1.629 | 0.821 |
| Parakeet (native pandas inputs) | 4.733 | 1.163 | 0.006 | 0.001 |
| cuDF (GPU) | 24.374 | — | 0.029 | — |
| pandas (eager) | — | 2.976 | — | 0.004 |
| Polars | — | 7.158 | — | 0.010 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 1,292.113 | 303.008 | 1,595.121 | 14 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 815.140 | 0.000 | 815.140 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Outer alignment of default ranges (4M and 6M rows)

![Outer alignment of default ranges (4M and 6M rows)](assets/release/pandas-range_alignment.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 37.152 | 2.541 | 0.313 | 0.133 |
| Parakeet (native pandas inputs) | 63.770 | 2.940 | 0.093 | 0.003 |
| cuDF (GPU) | 55.132 | — | 0.056 | — |
| pandas (eager) | — | 143.497 | — | 0.143 |
| Polars | — | 19.161 | — | 0.044 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 146.500 | 74.366 | 220.866 | 1 | 0 |
    | Parakeet (native pandas inputs) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 125.866 | 0.000 | 125.866 | 0 | 0 |
    | Parakeet (native pandas inputs) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Static query and column arithmetic (5M rows)

![Static query and column arithmetic (5M rows)](assets/release/pandas-query_eval.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.362 | 1.868 | 0.297 | 0.144 |
| Parakeet (native pandas input) | 22.562 | 2.936 | 0.025 | 0.003 |
| cuDF (GPU) | 4.114 | — | 0.006 | — |
| pandas (eager) | — | 60.382 | — | 0.091 |
| Polars | — | 3.691 | — | 0.006 |
| DuckDB | — | 12.670 | — | 0.023 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 103.002 | 187.048 | 290.050 | 0 | 0 |
    | Parakeet (native pandas input) | A100 | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 139.558 | 0.000 | 139.558 | 0 | 0 |
    | Parakeet (native pandas input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

### Dictionary-encoded indicator columns (20M rows)

![Dictionary-encoded indicator columns (20M rows)](assets/release/pandas-indicator_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parakeet.pandas) | 0.712 | 0.479 | 0.606 | 0.323 |
| Parakeet (native categorical input) | 17.749 | 0.905 | 0.230 | 0.002 |
| cuDF (GPU) | 8.974 | — | 0.013 | — |
| pandas (eager) | — | 145.257 | — | 0.149 |
| Polars | — | 5.630 | — | 0.006 |
| DuckDB | — | 187.198 | — | 0.190 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parakeet.pandas) | A100 | 454.955 | 130.413 | 585.368 | 0 | 0 |
    | Parakeet (native categorical input) | A100 | 190.025 | 1.088 | 191.113 | 5 | 0 |
    | Parakeet (parakeet.pandas) | 32-core CPU | 317.282 | 0.000 | 317.282 | 0 | 0 |
    | Parakeet (native categorical input) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

<!-- end measurements -->

## Climate arrays {#23-labeled-climate-arrays}

Align fields by dimension name, then compute temperature changes or spatial
means. Resident arrays omit xarray metadata handling.

[`labeled_arrays.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/labeled_arrays.py)

<!-- measurements labeled_arrays -->

### Weighted temperature differences (192 × 512 × 512)

![Weighted temperature differences (192 × 512 × 512)](assets/release/labeled_arrays-tendency.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.028 | 4.401 | 1.513 | 1.077 |
| Parakeet (resident arrays) | 0.623 | 3.471 | 0.124 | 0.153 |
| xarray with CuPy | 1.595 | — | 0.301 | — |
| JAX (jit) | 0.379 | 74.180 | 0.651 | 0.115 |
| PyTorch (eager) | 1.198 | 33.065 | 0.041 | 0.037 |
| PyTorch (torch.compile) | 0.276 | 2.731 | 3.870 | 2.247 |
| xarray with NumPy | — | 191.193 | — | 0.184 |
| Numba (parallel) | — | 17.060 | — | 0.875 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 1,146.940 | 325.771 | 1,472.711 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 115.054 | 0.777 | 115.831 | 3 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 922.781 | 0.000 | 922.781 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 145.177 | 0.000 | 145.177 | 0 | 0 |

### Datetime range and 4 × 3 spatial means (512 × 512 × 384)

![Datetime range and 4 × 3 spatial means (512 × 512 × 384)](assets/release/labeled_arrays-datetime_blocks.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (native xarray) | 1.912 | 2.552 | 0.768 | 0.286 |
| Parakeet (resident arrays) | 0.257 | 1.620 | 0.273 | 0.176 |
| xarray with CuPy | 1.965 | — | 0.171 | — |
| JAX (jit) | 0.593 | 52.189 | 0.528 | 0.068 |
| PyTorch (eager) | 1.723 | 51.229 | 0.076 | 0.052 |
| PyTorch (torch.compile) | 0.287 | 20.841 | 1.222 | 0.830 |
| xarray with NumPy | — | 635.789 | — | 0.648 |
| Numba (parallel) | — | 1.484 | — | 0.570 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (native xarray) | A100 | 410.313 | 347.131 | 757.444 | 0 | 0 |
    | Parakeet (resident arrays) | A100 | 110.090 | 157.381 | 267.471 | 0 | 0 |
    | Parakeet (native xarray) | 32-core CPU | 280.173 | 0.000 | 280.173 | 0 | 0 |
    | Parakeet (resident arrays) | 32-core CPU | 171.297 | 0.000 | 171.297 | 0 | 0 |

<!-- end measurements -->

## Posting indexes {#25-typed-posting-indexes}

Build an inverted index and count distinct documents for each query term.
CUDA timings include transfers. Python sets provide the reference.

[`local_containers.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/local_containers.py)

<!-- measurements local_containers -->

### Document frequency (262,144 term occurrences, 131,072 queries)

![Document frequency (262,144 term occurrences, 131,072 queries)](assets/release/local_containers-postings.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (typed postings) | 5.151 | 0.743 | 6.944 | 1.423 |
| CuPy | 1.965 | — | 0.591 | — |
| PyTorch (unique + bincount) | 2.272 | 3.508 | 0.099 | 0.008 |
| JAX (jit sort + segment_sum) | 1.593 | 8.114 | 0.127 | 0.080 |
| NumPy | — | 36.420 | — | 0.041 |
| Numba (parallel) | — | 0.342 | — | 2.068 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (typed postings) | A100 | 1,859.802 | 522.610 | 2,382.412 | 0 | 0 |
    | Parakeet (typed postings) | 32-core CPU | 1,281.890 | 0.000 | 1,281.890 | 0 | 0 |

<!-- end measurements -->

## Variable-length inputs {#27-irregular-histories-token-counts-and-grouped-products}

Multiply matrices of varying height, sum matching events in each history’s
last 50 ticks or count non-padding tokens. Inputs include empty groups.

[`ragged_inputs.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/ragged_inputs.py)

<!-- measurements ragged_inputs -->

### Packed grouped products (128 groups, 512 × 256 weights)

![Packed grouped products (128 groups, 512 × 256 weights)](assets/release/ragged_inputs-grouped_products.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.810 | 4.883 | 1.315 | 1.073 |
| Parakeet (per-group loop) | 19.552 | 4.853 | 1.432 | 0.111 |
| JAX ragged_dot | 10.524 | 245.991 | 8.653 | 0.263 |
| PyTorch (grouped matmul) | 4.275 | 5.500 | 0.031 | 0.013 |
| Numba (parallel) | — | 20.017 | — | 0.712 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 1,138.994 | 151.635 | 1,290.628 | 0 | 0 |
    | Parakeet (per-group loop) | A100 | 278.649 | 1,120.876 | 1,399.525 | 0 | 0 |
    | Parakeet | 32-core CPU | 925.286 | 0.000 | 925.286 | 0 | 0 |
    | Parakeet (per-group loop) | 32-core CPU | 100.010 | 0.000 | 100.010 | 0 | 0 |

### Windowed event sums (524,288 histories)

![Windowed event sums (524,288 histories)](assets/release/ragged_inputs-histories.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.555 | 2.461 | 0.945 | 0.739 |
| Parakeet (comprehension) | 0.533 | 2.413 | 0.212 | 0.123 |
| CuPy | 2.565 | — | 0.653 | — |
| PyTorch (eager) | 2.366 | 86.438 | 0.105 | 0.083 |
| PyTorch (torch.compile) | 1.780 | 56.121 | 3.543 | 2.323 |
| JAX (jit) | 1.183 | 54.727 | 0.452 | 0.101 |
| NumPy | — | 161.623 | — | 0.161 |
| Numba (parallel) | — | 2.393 | — | 0.583 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 877.041 | 60.977 | 938.018 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 113.199 | 91.893 | 205.092 | 0 | 0 |
    | Parakeet | 32-core CPU | 729.809 | 0.000 | 729.809 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 117.844 | 0.000 | 117.844 | 0 | 0 |

### Non-padding token counts (524,288 rows)

![Non-padding token counts (524,288 rows)](assets/release/ragged_inputs-tokens.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.238 | 0.421 | 0.156 | 0.091 |
| Parakeet (comprehension) | 0.242 | 0.452 | 0.090 | 0.091 |
| CuPy | 1.608 | — | 0.217 | — |
| PyTorch (eager) | 1.326 | 55.538 | 0.010 | 0.055 |
| PyTorch (torch.compile) | 1.323 | 54.987 | 0.321 | 0.720 |
| JAX (jit) | 1.032 | 50.855 | 0.047 | 0.080 |
| NumPy | — | 71.956 | — | 0.075 |
| Numba (parallel) | — | 1.183 | — | 0.335 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 85.930 | 64.914 | 150.844 | 0 | 0 |
    | Parakeet (comprehension) | A100 | 84.553 | 0.307 | 84.860 | 1 | 0 |
    | Parakeet | 32-core CPU | 87.955 | 0.000 | 87.955 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 87.783 | 0.000 | 87.783 | 0 | 0 |

<!-- end measurements -->

## JSON parsing {#28-data-parallel-json-and-ndjson-parsing}

Locate structural characters, parse log lines into typed columns or extract
nested fields. The checks use NumPy for structural positions and Python’s
`json.loads` for field values.

[`json_parsing.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/json_parsing.py)

<!-- measurements json_parsing -->

### JSON structural indexing (22.6 MB, 300k nested objects)

![JSON structural indexing (22.6 MB, 300k nested objects)](assets/release/json_parsing-structural_index.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural scan) | 5.548 | 57.073 | 1.753 | 1.125 |
| CuPy (vectorized) | 10.803 | — | 1.198 | — |
| PyTorch (CUDA vectorized) | 114.064 | — | 0.250 | — |
| JAX (jit associative_scan) | 7.957 | 214.497 | 5.047 | 0.494 |
| NumPy (vectorized) | — | 584.628 | — | 0.585 |
| PyTorch (vectorized) | — | 466.179 | — | 0.469 |
| Numba (serial scan) | — | 87.925 | — | 0.514 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural scan) | A100 | 1,189.820 | 527.597 | 1,717.417 | 0 | 0 |
    | Parakeet (structural scan) | 32-core CPU | 936.661 | 0.000 | 936.661 | 0 | 0 |

### NDJSON log to typed columns (27.7 MB, 500k records)

![NDJSON log to typed columns (27.7 MB, 500k records)](assets/release/json_parsing-ndjson_columns.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (parallel line parse) | 0.684 | 3.943 | 1.166 | 0.824 |
| CuPy RawKernel (parallel line parse) | 0.814 | — | 0.080 | — |
| cuDF (GPU read_json) | 31.269 | — | 0.119 | — |
| Python (json.loads) | — | 1,544.666 | — | 1.498 |
| orjson (loads) | — | 435.110 | — | 0.440 |
| pandas (read_json) | — | 760.795 | — | 0.779 |
| PyArrow (read_json) | — | 25.357 | — | 0.033 |
| Polars (read_ndjson) | — | 15.638 | — | 0.038 |
| Numba (parallel) | — | 17.285 | — | 2.801 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel line parse) | A100 | 995.360 | 159.262 | 1,154.623 | 0 | 0 |
    | Parakeet (parallel line parse) | 32-core CPU | 815.972 | 0.000 | 815.972 | 0 | 0 |

### Nested JSON array extraction (22.6 MB, 300k records)

![Nested JSON array extraction (22.6 MB, 300k records)](assets/release/json_parsing-nested_json.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (structural index + parse) | 7.220 | 58.119 | 1.005 | 0.462 |
| Python (json.loads + extract) | 879.108 | 623.490 | 0.886 | 0.629 |
| orjson (loads + extract) | 637.528 | 471.433 | 0.636 | 0.455 |
| pandas (json_normalize) | — | 2,362.697 | — | 2.382 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (structural index + parse) | A100 | 713.384 | 264.843 | 978.227 | 6 | 0 |
    | Parakeet (structural index + parse) | 32-core CPU | 395.669 | 0.000 | 395.669 | 0 | 0 |

<!-- end measurements -->

## Appendix · Compiler measurements {#compiler-measurements}

### Planning matrix and graph operations {#17-distributive-index-network-planning}

Compute expected rewards over four transitions, find reachable destinations
and minimize peak route delay. Compare shared and separate query, key and
value projections. The least-squares task measures per-feature cross-products.

[`index_networks.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/index_networks.py)

<!-- measurements index_networks -->

#### Four-step expected reward (4,096 states)

![Four-step expected reward (4,096 states)](assets/release/index_networks-chain.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.333 | 2.642 | 2.311 | 1.718 |
| Parakeet (source order) | 0.334 | 2.483 | 0.182 | 0.077 |
| JAX jit (factored) | 0.387 | 5.793 | 0.704 | 0.055 |
| PyTorch (factored) | 0.254 | 2.294 | 0.001 | 0.004 |
| PyTorch (torch.compile) | 0.246 | 2.391 | 2.732 | 2.176 |
| Numba (factored) | — | 2.279 | — | 0.581 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 1,965.498 | 314.731 | 2,280.228 | 0 | 0 |
    | Parakeet (source order) | A100 | 172.298 | 0.942 | 173.240 | 4 | 0 |
    | Parakeet (planned) | 32-core CPU | 1,564.859 | 0.000 | 1,564.859 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 70.852 | 0.000 | 70.852 | 0 | 0 |

#### Two-hop paths to active destinations (2,048 × 1,024 × 1,536)

![Two-hop paths to active destinations (2,048 × 1,024 × 1,536)](assets/release/index_networks-reachable.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.117 | 0.109 | 0.481 | 0.176 |
| Parakeet (source order) | 16.415 | 0.155 | 0.402 | 0.105 |
| JAX jit (factored) | 0.125 | 0.670 | 0.156 | 0.043 |
| PyTorch (factored) | 0.071 | 0.141 | 0.024 | 0.002 |
| PyTorch (torch.compile) | 0.071 | 0.308 | 0.563 | 0.833 |
| Numba (parallel) | — | 0.065 | — | 0.609 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 132.578 | 341.019 | 473.597 | 0 | 0 |
    | Parakeet (source order) | A100 | 108.803 | 270.390 | 379.193 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 172.783 | 0.000 | 172.783 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 102.115 | 0.000 | 102.115 | 0 | 0 |

#### Routes with the lowest peak delay (2,048 × 1,024 × 1,536)

![Routes with the lowest peak delay (2,048 × 1,024 × 1,536)](assets/release/index_networks-bottleneck.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (planned) | 0.124 | 0.051 | 0.523 | 0.121 |
| Parakeet (source order) | 23.643 | 18.439 | 0.447 | 0.125 |
| JAX jit (factored) | 0.122 | 1.427 | 0.159 | 0.049 |
| PyTorch (factored) | 0.067 | 0.135 | 0.030 | 0.001 |
| PyTorch (torch.compile) | 0.071 | 0.048 | 0.405 | 0.723 |
| Numba (parallel) | — | 0.043 | — | 0.801 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (planned) | A100 | 138.691 | 375.766 | 514.457 | 0 | 0 |
    | Parakeet (source order) | A100 | 109.019 | 308.571 | 417.591 | 1 | 0 |
    | Parakeet (planned) | 32-core CPU | 117.193 | 0.000 | 117.193 | 0 | 0 |
    | Parakeet (source order) | 32-core CPU | 103.435 | 0.000 | 103.435 | 0 | 0 |

#### Grouped-query Q/K/V (32,768 tokens, widths 512/256/256)

![Grouped-query Q/K/V (32,768 tokens, widths 512/256/256)](assets/release/index_networks-projections.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (shared tile) | 2.497 | 13.888 | 0.290 | 0.103 |
| Parakeet (separate projections) | 2.503 | 11.289 | 0.176 | 0.090 |
| JAX jit (factored) | 2.232 | 40.964 | 19.748 | 0.089 |
| PyTorch (factored) | 1.877 | 20.987 | 0.007 | 0.013 |
| PyTorch (torch.compile) | 2.446 | 20.607 | 0.545 | 0.767 |
| Numba (factored) | — | 24.390 | — | 0.469 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (shared tile) | A100 | 144.371 | 5.547 | 149.918 | 0 | 0 |
    | Parakeet (separate projections) | A100 | 151.300 | 9.700 | 161.000 | 0 | 0 |
    | Parakeet (shared tile) | 32-core CPU | 83.411 | 0.000 | 83.411 | 0 | 0 |
    | Parakeet (separate projections) | 32-core CPU | 70.652 | 0.000 | 70.652 | 0 | 0 |

#### Least-squares cross-products per feature (256 × 512 × 512)

![Least-squares cross-products per feature (256 × 512 × 512)](assets/release/index_networks-projected_moments.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet | 0.637 | 6.745 | 0.166 | 0.138 |
| Parakeet (NVRTC) | 0.659 | Not run on this backend | 0.189 | — |
| JAX jit | 0.559 | 7.915 | 0.464 | 0.024 |
| PyTorch (eager) | 1.491 | 54.428 | 0.015 | 0.050 |
| PyTorch (torch.compile) | 0.425 | 15.343 | 0.626 | 0.797 |
| Numba (parallel) | — | 83.818 | — | 0.686 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet | A100 | 94.870 | 57.156 | 152.026 | 0 | 0 |
    | Parakeet (NVRTC) | A100 | 92.970 | 90.472 | 183.442 | 0 | 0 |
    | Parakeet | 32-core CPU | 127.715 | 0.000 | 127.715 | 0 | 0 |

<!-- end measurements -->

### Dictionary labels {#20-dictionary-label-comparisons}

Find orders in transit or awaiting pickup across 64M nullable rows.
Host timings include conversion and transfer. Resident data starts on the device.

[`dictionary_columns.py`](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/dictionary_columns.py)

<!-- measurements dictionary_columns -->

#### Filter order status from host columns (64M rows)

![Filter order status from host columns (64M rows)](assets/release/dictionary_columns-native.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (pandas Categorical input) | 27.529 | 4.218 | 1.623 | 1.098 |
| Parakeet (Arrow input) | 100.775 | 55.117 | 0.692 | 0.354 |
| cuDF (GPU Categorical) | 13.815 | — | 0.047 | — |
| pandas Categorical | — | 40.723 | — | 0.039 |
| PyArrow (compute) | — | 2,536.347 | — | 2.541 |
| Polars (Categorical) | — | 59.112 | — | 0.069 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (pandas Categorical input) | A100 | 1,341.050 | 169.238 | 1,510.288 | 0 | 0 |
    | Parakeet (Arrow input) | A100 | 361.131 | 176.893 | 538.024 | 2 | 0 |
    | Parakeet (pandas Categorical input) | 32-core CPU | 941.032 | 0.000 | 941.032 | 0 | 0 |
    | Parakeet (Arrow input) | 32-core CPU | 293.282 | 0.000 | 293.282 | 0 | 0 |

#### Filter order status from resident codes (64M rows)

![Filter order status from resident codes (64M rows)](assets/release/dictionary_columns-packed.svg)

| Implementation | A100 median (ms) | 32-core CPU median (ms) | A100 first call (s) | 32-core CPU first call (s) |
|---|---:|---:|---:|---:|
| Parakeet (static dictionary) | 0.587 | 1.351 | 0.215 | 0.087 |
| JAX jit (static dictionary) | 0.280 | 8.312 | 0.085 | 0.051 |
| PyTorch (static dictionary) | 0.506 | 21.685 | 0.036 | 0.031 |
| PyTorch (torch.compile) | 0.185 | 29.606 | 2.953 | 2.152 |
| Numba (parallel) | — | 5.021 | — | 0.516 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (static dictionary) | A100 | 141.083 | 69.928 | 211.011 | 0 | 0 |
    | Parakeet (static dictionary) | 32-core CPU | 83.167 | 0.000 | 83.167 | 0 | 0 |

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
| Parakeet (NumPy style) · untiled | 8.624 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.686 | — | 192.0 | 16.0 |
| Parakeet (combinators) · untiled | 8.728 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.754 | — | 192.0 | 16.0 |

#### Exact 1-NN · 4,096 reference points

1,024 queries × 32 features

![Exact 1-NN · 4,096 reference points](assets/release/pairwise-4096.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 28.444 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 0.776 | — | 792.0 | 16.0 |
| Parakeet (combinators) · untiled | 28.465 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 0.808 | — | 792.0 | 16.0 |

#### Exact 1-NN · 16,384 reference points

1,024 queries × 32 features

![Exact 1-NN · 16,384 reference points](assets/release/pairwise-16384.svg)

| Implementation | A100 median (ms) | A100 first call (s) | Temporary global storage (KiB) | Shared score tile (KiB/block) |
|---|---:|---:|---:|---:|
| Parakeet (NumPy style) · untiled | 111.217 | — | 0.0 | 0.0 |
| Parakeet (NumPy style) · tiled | 1.116 | — | 3,168.0 | 16.0 |
| Parakeet (combinators) · untiled | 111.636 | — | 12.0 | 0.0 |
| Parakeet (combinators) · tiled | 1.010 | — | 3,168.0 | 16.0 |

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
| Parakeet (array expressions) | 0.252 | 1.116 |
| Parakeet (comprehension) | 0.157 | 0.266 |
| Parakeet (parallel primitives) | 0.182 | 0.269 |
| Parakeet (mapped kernel) | 0.158 | 0.260 |
| Parakeet (for loop) | 0.129 | 0.265 |
| Numba (parallel) | 0.081 | 0.718 |
| Faiss (IndexFlatL2) | 0.052 | 0.001 |
| SciPy (cKDTree) | 2.065 | 0.003 |
| scikit-learn (brute) | 2.645 | 0.011 |
| PyKeOps | 0.066 | 5.332 |
| NumPy | 7.147 | 0.009 |
| PyTorch (cdist) | 62.009 | 0.057 |
| torch.compile | 0.080 | 3.011 |
| PyTorch (blocked GEMM) | 55.973 | 0.043 |
| torch.compile (blocked GEMM) | 0.111 | 0.109 |
| JAX jit (blocked GEMM) | 0.299 | 0.073 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 979.650 | 0.000 | 979.650 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 263.136 | 0.000 | 263.136 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 266.293 | 0.000 | 266.293 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 257.047 | 0.000 | 257.047 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 261.129 | 0.000 | 261.129 | 0 | 0 |

#### Gaussian RBF kernel regression

256 × 3 · 1,024 × 3 · 1,024 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-256-3.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.310 | 1.190 |
| Parakeet (nn helpers) | 0.314 | 0.094 |
| Parakeet (comprehension) | 0.094 | 0.343 |
| Parakeet (parallel primitives) | 0.317 | 0.089 |
| Parakeet (for loop) | 0.344 | 0.179 |
| Numba (parallel) | 5.994 | 1.132 |
| PyKeOps | 5.998 | 5.393 |
| SciPy (cdist) | 1.203 | 0.004 |
| NumPy | 7.814 | 0.008 |
| PyTorch (cdist) | 71.995 | 0.097 |
| torch.compile | 20.994 | 0.998 |
| PyTorch (blocked GEMM) | 76.703 | 0.069 |
| torch.compile (blocked GEMM) | 20.992 | 0.146 |
| JAX jit (blocked GEMM) | 0.694 | 0.053 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 1,185.630 | 0.000 | 1,185.630 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 90.431 | 0.000 | 90.431 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 339.621 | 0.000 | 339.621 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 85.597 | 0.000 | 85.597 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 175.838 | 0.000 | 175.838 | 0 | 0 |

#### Exact 1-NN search

1,024 × 32 · 4,096 × 32

![Exact 1-NN search](assets/release/shape_reuse-nn-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.762 | 0.264 |
| Parakeet (comprehension) | 0.907 | 0.002 |
| Parakeet (parallel primitives) | 0.740 | 0.001 |
| Parakeet (mapped kernel) | 0.753 | 0.001 |
| Parakeet (for loop) | 0.762 | 0.001 |
| Numba (parallel) | 8.458 | 0.010 |
| Faiss (IndexFlatL2) | 8.997 | 0.010 |
| SciPy (cKDTree) | 9.340 | 0.010 |
| scikit-learn (brute) | 84.767 | 0.144 |
| PyKeOps | 2.344 | 5.343 |
| NumPy | 296.956 | 0.297 |
| PyTorch (cdist) | 77.000 | 0.074 |
| torch.compile | 38.994 | 0.891 |
| PyTorch (blocked GEMM) | 259.866 | 0.297 |
| torch.compile (blocked GEMM) | 0.964 | 0.839 |
| JAX jit (blocked GEMM) | 3.011 | 0.057 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 259.145 | 0.000 | 259.145 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (mapped kernel) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 0.000 | 0.000 | 0.000 | 0 | 0 |

#### Gaussian RBF kernel regression

1,024 × 32 · 4,096 × 32 · 4,096 × 4

![Gaussian RBF kernel regression](assets/release/shape_reuse-rbf-1024-32.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 1.558 | 0.004 |
| Parakeet (nn helpers) | 1.537 | 0.004 |
| Parakeet (comprehension) | 1.637 | 0.003 |
| Parakeet (parallel primitives) | 1.515 | 0.003 |
| Parakeet (for loop) | 3.784 | 0.005 |
| Numba (parallel) | 13.953 | 0.010 |
| PyKeOps | 12.929 | 5.387 |
| SciPy (cdist) | 72.069 | 0.073 |
| NumPy | 326.777 | 0.319 |
| PyTorch (cdist) | 103.848 | 0.146 |
| torch.compile | 3.442 | 0.975 |
| PyTorch (blocked GEMM) | 363.857 | 0.347 |
| torch.compile (blocked GEMM) | 1.201 | 0.970 |
| JAX jit (blocked GEMM) | 3.984 | 0.066 |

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
| Parakeet (array expressions) | 0.368 | 0.310 |
| Parakeet (nn helpers) | 0.317 | 0.109 |
| Parakeet (parallel primitives) | 0.320 | 0.641 |
| Numba (parallel) | 1.918 | 0.923 |
| NumPy | 5.231 | 0.014 |
| PyTorch SDPA | 130.925 | 0.264 |
| torch.compile | 148.487 | 0.231 |
| JAX jit (causal SDPA) | 1.185 | 0.067 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 302.182 | 0.000 | 302.182 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 104.649 | 0.000 | 104.649 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 636.360 | 0.000 | 636.360 | 0 | 0 |

#### Linear cross-entropy

512 × 128 · 128 × 2,048 · 512

![Linear cross-entropy](assets/release/shape_reuse-cce-512-128.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (array expressions) | 0.692 | 0.227 |
| Parakeet (nn helpers) | 0.711 | 0.079 |
| Parakeet (parallel primitives) | 0.703 | 0.230 |
| Numba (parallel) | 35.997 | 0.586 |
| NumPy | 2.985 | 0.009 |
| PyTorch (cross_entropy) | 12.002 | 0.029 |
| torch.compile | 0.155 | 1.015 |
| JAX jit (blocked logsumexp) | 1.993 | 0.073 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (array expressions) | 32-core CPU | 223.271 | 0.000 | 223.271 | 0 | 0 |
    | Parakeet (nn helpers) | 32-core CPU | 75.535 | 0.000 | 75.535 | 0 | 0 |
    | Parakeet (parallel primitives) | 32-core CPU | 225.582 | 0.000 | 225.582 | 0 | 0 |

#### GBDT histogram split

3 inputs · 262,144 each

![GBDT histogram split](assets/release/shape_reuse-split-262144.svg)

| Implementation | 32-core CPU median (ms) | 32-core CPU first call (s) |
|---|---:|---:|
| Parakeet (parallel primitives) | 0.118 | 0.181 |
| Parakeet (comprehension) | 0.108 | 0.171 |
| Parakeet (array expressions) | 0.113 | 0.174 |
| Parakeet (for loop) | 0.118 | 0.173 |
| Numba (parallel) | 0.087 | 1.286 |
| Numba (serial) | 0.272 | 0.294 |
| NumPy | 0.741 | 0.001 |
| PyTorch (scatter_add) | 0.633 | 0.001 |
| torch.compile | 0.655 | 0.881 |
| JAX jit (segment sum) | 0.541 | 0.062 |

??? note "Compilation during the first call"

    | Implementation | Device | Specialization (ms) | Deferred CUDA (ms) | Combined (ms) | Kernel hits | Binary hits |
    |---|---|---:|---:|---:|---:|---:|
    | Parakeet (parallel primitives) | 32-core CPU | 177.246 | 0.000 | 177.246 | 0 | 0 |
    | Parakeet (comprehension) | 32-core CPU | 167.063 | 0.000 | 167.063 | 0 | 0 |
    | Parakeet (array expressions) | 32-core CPU | 170.544 | 0.000 | 170.544 | 0 | 0 |
    | Parakeet (for loop) | 32-core CPU | 169.301 | 0.000 | 169.301 | 0 | 0 |

<!-- end measurements -->

## Hardware and methodology {#hardware-methodology-and-raw-data}

Both Google Cloud runs use matched inputs. The CPU uses one thread per
physical core. CUDA calls synchronize before timing ends. The suite normally
times five calls and caps repeats for calls over two seconds. It skips some
very slow comparators. A second pass uses `PARAKEET_BLAS=0`.

[Comparison setup](https://github.com/iskandr/parakeet/blob/v2.8.0/benchmarks/README.md#reproducing-the-a100-comparisons) · [Release source](https://github.com/iskandr/parakeet/tree/v2.8.0/benchmarks) · [Earlier results](benchmarks-archive.md)

<!-- hardware records -->

Measured commit [`e0350770d38c`](https://github.com/iskandr/parakeet/commit/e0350770d38cfa6a2a243c2a115f2b983bd7e39e).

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
