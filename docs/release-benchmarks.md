# Benchmarks

Parakeet compiles idiomatic Python and NumPy into native multi-core CPU and GPU
code using algebraic fusion, cache- and shared-memory tiling, and automatic
differentiation. This page compares Parakeet head-to-head against both general
array compilers ([`torch.compile`](https://pytorch.org/docs/stable/generated/torch.compile.html),
[JAX `jit`](https://docs.jax.dev/en/latest/jit-compilation.html),
[Numba](https://numba.pydata.org/), [CuPy](https://cupy.dev/),
[NumPy](https://numpy.org/)) and domain-specific libraries
([Faiss](https://github.com/facebookresearch/faiss),
[PyKeOps](https://www.kernel-operations.io/keops/),
[scikit-learn](https://scikit-learn.org/), [SciPy](https://scipy.org/),
[XGBoost](https://xgboost.readthedocs.io/),
[LightGBM](https://lightgbm.readthedocs.io/),
[PyTorch SDPA](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html),
[rapidfuzz](https://github.com/rapidfuzz/RapidFuzz),
[edlib](https://github.com/Martinsos/edlib),
[parasail](https://github.com/jeffdaily/parasail),
[Biopython](https://biopython.org/), [Biotite](https://www.biotite-python.org/),
[RDKit](https://www.rdkit.org/), and
[minimap2](https://github.com/lh3/minimap2)).

Every chart on this page is a standalone single-panel figure rendered directly
from committed raw JSON timing samples, showing individual warmed replicates,
the interquartile range (IQR), and the median. Where multiple Python coding
styles (NumPy broadcasting, comprehensions, explicit `par.*` operators, wrapped
helpers, sequential loops, or `par.nn.Module` vs. functional models) or CUDA
compiler backends (`nvrtc`, `nvcc -O3`, direct PTX) were measured, all variants
are plotted side by side.

## Overview

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>GPU Pairwise &amp; Monoidal Kernels</strong></div>

On large-scale exact 1-NN and RBF regression (`1.07B` pairs on A100), Parakeet's
online tiled reductions never allocate the `137 GB` pair matrix (where CuPy
OOMs), beating JAX `jit` by **2.5–4.7×** and `torch.compile` broadcasting by
**1.5–2.4×**.

[Jump to GPU workloads](#gpu-workloads-nvidia-a100)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>End-to-End nanoGPT &amp; CUDA Compilers</strong></div>

Compiling forward, backward, and Adam with **zero cuBLAS**, Parakeet TF32 beats
PyTorch eager on small and medium nanoGPT (`5.03 ms` and `13.93 ms`). NVRTC and
`nvcc -O3` tie within 0.2%, while direct PTX cuts cold compile time by 13.4%.

[Jump to nanoGPT &amp; compilers](#end-to-end-nanogpt-training-nvidia-a100)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>32-Core CPU Arrays, Trees &amp; Scientific Suite</strong></div>

On 32 CPU cores, Parakeet leads Gaussian RBF (`2.93 ms`), Mandelbrot
(`3.58 ms`, **1.69×** faster than Numba parallel), and parallel EMA prefix scan
(`14.56 ms`, **1.87×** faster than Numba 1T and **4.0×** faster than SciPy
`lfilter`), beats LightGBM on skewed GBDT trees (`4.62 ms`), and is **3.0×**
faster than scikit-learn on K-means.

[Jump to CPU &amp; scientific suites](#multi-core-cpu-workloads-32-core-cpu)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Bioinformatics &amp; Structural Biology</strong></div>

Compared against C/C++ libraries, Numba, and naive Python/DP formulations,
Parakeet runs **6.3×** faster than `rapidfuzz` and **8.2×** faster than `edlib`
on edit distance, **6.0×** faster than `parasail` on Gotoh, **9.7×** faster
than PyTorch batched SVD on Kabsch RMSD, and **1,126 Mbp/s** on long-read RNA.

[Jump to bioinformatics](#bioinformatics-and-structural-biology-32-core-cpu)
</div>

</div>

### On this page

1. [GPU workloads (NVIDIA A100)](#gpu-workloads-nvidia-a100)
    * [Large-scale GPU workloads](#large-scale-gpu-workloads)
    * [Release-scale GPU workloads](#release-scale-gpu-workloads)
    * [Scaling exact 1-NN with reference count](#scaling-exact-1-nn-with-reference-count)
2. [End-to-end nanoGPT training (NVIDIA A100)](#end-to-end-nanogpt-training-nvidia-a100)
3. [CUDA compiler backends: NVRTC vs. `nvcc -O3` vs. direct PTX](#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx)
4. [Multi-core CPU workloads (32-core CPU)](#multi-core-cpu-workloads-32-core-cpu)
    * [Pairwise search, kernel regression, and histograms](#pairwise-search-kernel-regression-and-histograms)
    * [GBDT decision-tree training](#gbdt-decision-tree-training)
5. [Scientific computing (Numba benchmark suite, 32-core CPU)](#scientific-computing-numba-benchmark-suite-32-core-cpu)
6. [Bioinformatics and structural biology (32-core CPU)](#bioinformatics-and-structural-biology-32-core-cpu)
7. [Hardware, methodology, and raw data](#hardware-methodology-and-raw-data)
8. [Earlier hardware baselines](#earlier-hardware-baselines)

---

## GPU workloads (NVIDIA A100)

### Large-scale GPU workloads

At large problem sizes where materializing intermediate score matrices takes
tens of gigabytes, Parakeet's algebraic rewrites keep working sets in shared
memory and registers instead of HBM.

<figure markdown="span">
  ![Large-scale exact 1-NN search latency on NVIDIA A100](assets/bench-1nn-large-a100.svg)
  <figcaption><strong>Figure 1.</strong> Large-scale exact 1-NN search (16,384 × 65,536 × 32; 1.07 billion pairs) on NVIDIA A100. CuPy OOMs attempting to allocate 137.4 GB; all four parallel Parakeet styles tie at 13.9 ms (4.7× faster than JAX jit).</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale Gaussian RBF regression latency on NVIDIA A100](assets/bench-rbf-large-a100.svg)
  <figcaption><strong>Figure 2.</strong> Large-scale Gaussian / RBF kernel regression (16,384 × 65,536 × 32) on NVIDIA A100. CuPy OOMs (137.4 GB) and <code>torch.compile (cdist)</code> fails the TF32 accuracy check (max abs err 0.007); Parakeet beats <code>torch.compile (broadcast)</code>, PyTorch <code>cdist</code>, and JAX <code>jit</code>.</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale causal self-attention latency on NVIDIA A100](assets/bench-attn-large-a100.svg)
  <figcaption><strong>Figure 3.</strong> Large-scale causal self-attention (4 × 16 × 4,096 × 64, float32) on NVIDIA A100. Parakeet online monoidal tiling with Law 5 causal block skipping runs 2.68× faster than CuPy, trailing cuDNN SDPA and JAX jit.</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale GBDT histogram split latency on NVIDIA A100](assets/bench-gbdt-large-a100.svg)
  <figcaption><strong>Figure 4.</strong> Large-scale GBDT gradient/Hessian histogram and best split (10,000,000 × 256 bins) on NVIDIA A100. All four Parakeet styles fuse into one atomic scatter pass (3.70–3.75 ms), 1.82× faster than PyTorch <code>scatter_add</code> and CuPy and within 9% of JAX and <code>torch.compile</code>.</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale linear cross-entropy latency on NVIDIA A100](assets/bench-cce-large-a100.svg)
  <figcaption><strong>Figure 5.</strong> Large-scale linear cross-entropy (4,096 × 512 × 65,536) on NVIDIA A100. Parakeet avoids allocating the 1 GiB logit matrix, but currently pays for uncoalesced scalar loads along the vocabulary projection matrix compared with cuBLAS-backed PyTorch and JAX.</figcaption>
</figure>

| Workload (NVIDIA A100, TF32) | Parakeet (best / styles) | PyTorch eager / specialist | `torch.compile` | JAX `jit` | Specialist (`Faiss` / `PyKeOps`) | CuPy |
|---|---:|---:|---:|---:|---:|---:|
| Exact 1-NN (`16,384 × 65,536 × 32`) | **13.90 ms** (all 4 styles `13.90–13.93`) | 21.22 ms (`cdist`) | 6.73 ms (`cdist`) / 33.04 ms (bcast) | 64.90 ms | 8.16 ms (`Faiss`) / 17.60 ms (`KeOps`) | OOM (`137 GB`) |
| Gaussian RBF (`16,384 × 65,536 × 32`) | **28.85 ms** (NumPy / helpers / par) | 46.28 ms (`cdist`) | 42.56 ms (bcast; `cdist` tol fail) | 73.50 ms | 21.79 ms (`PyKeOps`) | OOM (`137 GB`) |
| Causal attention (`4 × 16 × 4,096 × 64`) | **23.54 ms** (helpers / `23.58` NumPy) | 6.59 ms (`SDPA`) | 6.75 ms (`SDPA`) | 14.89 ms | - | 62.99 ms |
| GBDT split (`10,000,000 × 256`) | **3.70 ms** (all 4 styles `3.70–3.75`) | 6.75 ms (scatter) | 3.45 ms | 3.41 ms | - | 6.73 ms |
| Linear CE (`4,096 × 512 × 65,536`) | **151.71 ms** (0 logit buffer) | 6.19 ms (`cross_entropy`) | 3.28 ms | 4.28 ms | - | 19.37 ms |

> **Style equivalence on GPU:** Every Parakeet spelling that lowers to tiled
> monoidal operators emits the same CUDA kernel and ties within measurement
> noise. Spellings that explicitly allocate a per-row intermediate inside an
> outer parallel loop (`rbf_regression_comp`, `causal_attention_par`,
> `cross_entropy_par`) are rejected under strict `--device cuda` dispatch rather
> than silently falling back to CPU.

### Release-scale GPU workloads

<figure markdown="span">
  ![Release-scale exact 1-NN search latency on NVIDIA A100](assets/bench-1nn-gpu-a100.svg)
  <figcaption><strong>Figure 6.</strong> Exact 1-NN search (1,024 × 4,096 × 32, float32) on NVIDIA A100. Parakeet (NumPy, comprehension, nested <code>par.map</code>: 0.237–0.243 ms) beats <code>torch.compile</code>, PyTorch <code>cdist</code>, JAX <code>jit</code>, PyKeOps, and CuPy, trailing only Faiss.</figcaption>
</figure>

<figure markdown="span">
  ![Release-scale Gaussian RBF regression latency on NVIDIA A100](assets/bench-rbf-gpu-a100.svg)
  <figcaption><strong>Figure 7.</strong> Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on NVIDIA A100 across Parakeet styles, PyTorch, JAX, PyKeOps, and CuPy.</figcaption>
</figure>

### Scaling exact 1-NN with reference count

Eliminating the materialized `Q × R` distance matrix changes both memory
scaling and GPU throughput. Both broadcasting NumPy and nested
[`par.map`](operators.md#map) compile to the same tiled pairwise fold with zero
host transfers and exact first-index tie/NaN semantics.

<figure markdown="span">
  ![GPU exact 1-NN pairwise fold scaling on NVIDIA A100](assets/bench-scaling-1nn-a100.svg)
  <figcaption><strong>Figure 8.</strong> Exact 1-NN GPU latency scaling from 1,024 to 16,384 references (Q = 1,024, D = 32) on NVIDIA A100: tiled pairwise fold vs. untiled materialized baseline (206× speedup at R = 16,384).</figcaption>
</figure>

<figure markdown="span">
  ![GPU exact 1-NN global scratch memory scaling from 1,024 to 16,384 references](assets/bench-scaling-1nn-memory.svg)
  <figcaption><strong>Figure 9.</strong> Exact 1-NN global device scratch memory scaling from 1,024 to 16,384 references: 21× reduction (64 MiB down to 3.0 MiB + 16 KiB shared memory per block).</figcaption>
</figure>

| References (`Q = 1,024, D = 32`) | A100 Untiled | A100 Tiled (NumPy) | A100 Tiled (`par.map`) | L4 `1.0.0` | L4 Tiled (NumPy) | A10G Tiled (NumPy) | Untiled Scratch | Tiled Scratch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 8.234 ms | **0.236 ms** | **0.242 ms** | 0.361 ms | **0.197 ms** | **0.135 ms** | 4 MiB | **192 KiB** |
| 4,096 | 25.199 ms | **0.245 ms** | **0.244 ms** | 0.787 ms | **0.241 ms** | **0.190 ms** | 16 MiB | **768 KiB** |
| 16,384 | 100.270 ms | **0.486 ms** | **0.546 ms** | 2.597 ms | **0.542 ms** | **0.458 ms** | 64 MiB | **3.0 MiB** |

---

## End-to-end nanoGPT training (NVIDIA A100)

Each step runs the full forward pass, reverse-mode backpropagation, and Adam
update (4 attention heads, median of 20 warmed steps). Parakeet compiles every
GEMM, attention, LayerNorm, and Adam kernel natively with **zero cuBLAS calls**
and compares four implementations: functional TF32, Pythonic
[`par.nn.Module`](gallery/nanogpt.md) TF32, functional FP32, and a host-Adam
FP32 ablation measuring the round-trip cost (56 host uploads + 54 downloads per
step on `L=4`) of leaving the optimizer outside `@par.jit`.

<figure markdown="span">
  ![Small nanoGPT training step times on NVIDIA A100](assets/bench-nanogpt-small-a100.svg)
  <figcaption><strong>Figure 10.</strong> Small nanoGPT training step latency (B=16, T=64, C=128, L=2, H=4; forward + backward + Adam) on NVIDIA A100 across Parakeet functional, <code>par.nn.Module</code>, host-Adam, PyTorch, and JAX.</figcaption>
</figure>

<figure markdown="span">
  ![Medium nanoGPT training step times on NVIDIA A100](assets/bench-nanogpt-med-a100.svg)
  <figcaption><strong>Figure 11.</strong> Medium nanoGPT training step latency (B=32, T=128, C=256, L=4, H=4; forward + backward + Adam) on NVIDIA A100. Parakeet functional TF32 (13.93 ms) and <code>par.nn.Module</code> TF32 (15.43 ms) beat PyTorch eager (17.82 ms) with zero cuBLAS.</figcaption>
</figure>

| Implementation (NVIDIA A100) | Small step (`L=2`) | Small cold compile | Medium step (`L=4`) | Medium cold compile |
|---|---:|---:|---:|---:|
| **Parakeet (functional, TF32)** | **5.03 ms** | 8.4 s | **13.93 ms** | 19.8 s |
| **Parakeet (`par.nn.Module`, TF32)** | **5.78 ms** | 12.7 s | **15.43 ms** | 27.1 s |
| **Parakeet (functional, FP32)** | **5.69 ms** | 13.3 s | **26.98 ms** | 24.7 s |
| Parakeet (host Adam, FP32) | 9.00 ms | 5.4 s | 56.70 ms | 16.3 s |
| PyTorch (eager, FP32) | 9.30 ms | 0.6 s | 17.82 ms | 0.04 s |
| `torch.compile` (FP32) | 3.61 ms | 15.2 s | 8.62 ms | 18.7 s |
| `torch.compile` (TF32) | 3.68 ms | 5.4 s | 6.16 ms | 15.4 s |
| `torch.compile` (SDPA, TF32) | 3.80 ms | 10.0 s | 7.28 ms | 14.0 s |
| JAX (`jit`, FP32) | 2.09 ms | 63.4 s | 12.22 ms | 79.9 s |
| JAX (`jit`, TF32) | 1.72 ms | 20.7 s | 6.05 ms | 31.4 s |

---

## CUDA compiler backends: NVRTC vs. `nvcc -O3` vs. direct PTX

Parakeet supports three selectable CUDA code-generation pipelines via
`par.config.cuda_compiler` (or `PARAKEET_CUDA_COMPILER`): `"nvrtc"` (default),
`"nvcc"` (standalone `nvcc -O3`), and `"ptx"` (Parakeet's direct SSA PTX 7.8
emitter loaded via `cuModuleLoadDataEx`, falling back to NVRTC for libm and
tensor-core kernels). All three were timed back-to-back with a cleared disk
cache on the same NVIDIA A100.

<figure markdown="span">
  ![CUDA compiler comparison on A100 for small nanoGPT](assets/bench-a100-compilers-small.svg)
  <figcaption><strong>Figure 12.</strong> Direct PTX vs. NVRTC vs. standalone <code>nvcc -O3</code> (fresh cache, TF32) on small nanoGPT (16 × 64 × 128 × 2L) on NVIDIA A100.</figcaption>
</figure>

<figure markdown="span">
  ![CUDA compiler comparison on A100 for medium nanoGPT](assets/bench-a100-compilers-med.svg)
  <figcaption><strong>Figure 13.</strong> Direct PTX vs. NVRTC vs. standalone <code>nvcc -O3</code> (fresh cache, TF32) on medium nanoGPT (32 × 128 × 256 × 4L) on NVIDIA A100. NVRTC and <code>nvcc -O3</code> tie at 13.66–13.68 ms; direct PTX compiles 13.4% faster (23.4 s) at 16.00 ms steady-state.</figcaption>
</figure>

| CUDA compiler backend (`cuda_compiler=`) | Small step (`L=2`) | Small compile (`#kernels`) | Medium step (`L=4`) | Medium compile (`#kernels`) |
|---|---:|---:|---:|---:|
| **Parakeet (NVRTC, TF32)** | **5.056 ms** | 11.8 s (`41` NVRTC) | **13.661 ms** | 27.0 s (`44` NVRTC) |
| **Parakeet (`nvcc -O3`, TF32)** | **5.015 ms** | 12.5 s (`41` `nvcc`) | **13.682 ms** | 26.6 s (`44` `nvcc`) |
| **Parakeet (direct PTX, TF32)** | **5.041 ms** | 14.5 s (`29` PTX / `12` NVRTC) | **15.999 ms** | **23.4 s** (`32` PTX / `12` NVRTC) |

NVRTC and `nvcc -O3` share NVIDIA's `cicc` optimizer and land within 0.2% of
each other (`13.66` vs. `13.68 ms`). Direct PTX cuts cold medium-model compile
time by **13.4%** (`27.0 → 23.4 s`) by bypassing C parsing and `cicc` for 32 of
the 44 unique kernels, while giving up ~17% steady-state speed on memory-bound
elementwise and reduction kernels. Keeping all three options lets users pick
`"nvrtc"` or `"nvcc"` for peak throughput and `"ptx"` for faster cold builds.

---

## Multi-core CPU workloads (32-core CPU)

### Pairwise search, kernel regression, and histograms

Measured on a 32-core x86_64 Linux host (`32` threads, `n = 11` warmed
replicates) against Faiss, PyKeOps, Numba, SciPy, scikit-learn, PyTorch, and
NumPy.

<figure markdown="span">
  ![CPU exact 1-NN search latency on 32-core CPU](assets/bench-1nn-cpu-cpu32.svg)
  <figcaption><strong>Figure 14.</strong> CPU exact 1-NN search (1,024 × 4,096 × 32, float32) on 32 cores. All four parallel Parakeet styles (1.37–1.52 ms) beat PyKeOps (1.72 ms), Numba parallel (2.54 ms), SciPy <code>cKDTree</code> (12.22 ms), scikit-learn brute (15.29 ms), PyTorch <code>cdist</code> (174.4 ms), and NumPy (203.1 ms), trailing only Faiss (0.648 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian RBF regression latency on 32-core CPU](assets/bench-rbf-cpu-cpu32.svg)
  <figcaption><strong>Figure 15.</strong> CPU Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on 32 cores. Parakeet comprehension (2.93 ms) leads every baseline, beating Numba parallel (3.96 ms), PyKeOps (4.23 ms), SciPy <code>cdist</code> (71.9 ms), PyTorch <code>cdist</code> (219.6 ms), and NumPy (261.5 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT histogram split latency on 32-core CPU](assets/bench-split-cpu-cpu32.svg)
  <figcaption><strong>Figure 16.</strong> CPU GBDT gradient/Hessian histogram accumulation and best split (262,144 × 256 bins) on 32 cores across all four Parakeet styles vs. Numba, PyTorch scatter, and NumPy.</figcaption>
</figure>

| Implementation (32-core CPU) | Exact 1-NN (`1024×4096×32`) | Gaussian RBF (`1024×4096×32`) | GBDT Split (`262,144×256`) |
|---|---:|---:|---:|
| **Parakeet (par operators)** | **1.371 ms** | **4.243 ms** | **0.558 ms** |
| **Parakeet (comprehension)** | **1.499 ms** | **2.932 ms** | **0.618 ms** |
| **Parakeet (NumPy)** | **1.519 ms** | **4.029 ms** | **0.462 ms** |
| **Parakeet (nested `par.map` / helpers)** | **1.521 ms** | **4.175 ms** | - |
| Parakeet (loop, 1T / fused split) | 319.572 ms | 834.151 ms | **0.541 ms** |
| [Faiss `IndexFlatL2`](https://github.com/facebookresearch/faiss) | **0.648 ms** | - | - |
| [PyKeOps `Genred`](https://www.kernel-operations.io/keops/) | 1.722 ms | 4.229 ms | - |
| [Numba](https://numba.pydata.org/) (parallel) | 2.539 ms | 3.961 ms | **0.139 ms** |
| [Numba](https://numba.pydata.org/) (1T) | - | - | 0.212 ms |
| [SciPy](https://scipy.org/) (`cKDTree` / `cdist`) | 12.222 ms | 71.860 ms | - |
| [scikit-learn](https://scikit-learn.org/) (brute) | 15.291 ms | - | - |
| [PyTorch](https://pytorch.org/) (`cdist` / scatter) | 174.351 ms | 219.617 ms | 0.367 ms |
| [NumPy](https://numpy.org/) | 203.132 ms | 261.487 ms | 0.636 ms |

### GBDT decision-tree training

Comparing Parakeet's compiled pure-BFS and adaptive BFS→DFS histogram tree
builders (with sibling histogram subtraction) against XGBoost, LightGBM, and
scikit-learn's Cython `HistGradientBoosting` (`50,000 × 16`, 32 bins, depth 6).

<figure markdown="span">
  ![CPU GBDT tree training on balanced dataset, 32-core CPU](assets/bench-trees-balanced-cpu32.svg)
  <figcaption><strong>Figure 17.</strong> Single depth-6 GBDT tree on a balanced 50,000 × 16 dataset (32 cores): Parakeet pure BFS (8.41 ms) and BFS→DFS (8.90 ms) run 5.4–5.7× faster than scikit-learn HistGB (48.01 ms), behind C++ XGBoost (3.03 ms) and LightGBM (3.73 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT tree training on skewed dataset, 32-core CPU](assets/bench-trees-skewed-cpu32.svg)
  <figcaption><strong>Figure 18.</strong> Single depth-6 GBDT tree on a skewed 50,000 × 16 dataset (32 cores): Parakeet BFS→DFS (4.62 ms) beats both pure BFS (4.85 ms) and LightGBM (6.12 ms), and runs 8.6× faster than scikit-learn HistGB (39.70 ms).</figcaption>
</figure>

| Implementation (`50,000 × 16`, 32 bins, depth 6) | Balanced dataset | Skewed dataset |
|---|---:|---:|
| [XGBoost](https://xgboost.readthedocs.io/) (`hist`, 1 tree) | **3.03 ms** | **3.10 ms** |
| [LightGBM](https://lightgbm.readthedocs.io/) (1 tree) | **3.73 ms** | 6.12 ms |
| **Parakeet (BFS→DFS, 32T)** | **8.90 ms** | **4.62 ms** |
| **Parakeet (pure BFS, 32T)** | **8.41 ms** | **4.85 ms** |
| Parakeet (pure BFS, 1T) | 12.90 ms | 5.49 ms |
| Parakeet (BFS→DFS, 1T) | 13.06 ms | 5.68 ms |
| [scikit-learn](https://scikit-learn.org/) (`HistGB`) | 48.01 ms | 39.70 ms |

---

## Scientific computing (Numba benchmark suite, 32-core CPU)

Six classic scientific computing kernels commonly used to benchmark Numba and
array compilers—Black-Scholes option pricing, Mandelbrot fractal iteration,
direct `O(N²)` N-body forces, a 2D 5-point Jacobi PDE stencil, an exponential
moving average (EMA) recurrence, and a K-means Lloyd iteration—implemented in
[`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)
and timed on 32 cores against Numba (`@njit(parallel=True)` and 1T), NumPy,
SciPy, PyTorch, and scikit-learn.

<figure markdown="span">
  ![Black-Scholes option pricing on 32-core CPU](assets/bench-sci-blackscholes-cpu32.svg)
  <figcaption><strong>Figure 19.</strong> Black-Scholes European call pricing (2,000,000 float64 options, 32 cores). Parakeet NumPy (4.49 ms) and comprehension (4.83 ms) run 42–46× faster than NumPy (205.0 ms) and 22–24× faster than single-threaded Numba (105.6 ms), trailing parallel Numba (2.33 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Mandelbrot set on 32-core CPU](assets/bench-sci-mandelbrot-cpu32.svg)
  <figcaption><strong>Figure 20.</strong> Mandelbrot escape-time grid (1,024 × 1,024, 100 max iterations, 32 cores). Parakeet comprehension (3.58 ms) and <code>par</code> operators (3.75 ms) beat parallel Numba (6.04 ms, 1.69× faster) and vectorized NumPy (1,495 ms, 418× faster).</figcaption>
</figure>

<figure markdown="span">
  ![Direct N-body gravitational force on 32-core CPU](assets/bench-sci-nbody-cpu32.svg)
  <figcaption><strong>Figure 21.</strong> Direct N-body gravitational acceleration (4,096 bodies, 16.8M pairs, 32 cores). Parakeet <code>par</code> operators (2.99 ms) runs 121× faster than PyTorch (361.6 ms) and 317× faster than NumPy (947.4 ms), behind parallel Numba (1.90 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2D 5-point Jacobi stencil on 32-core CPU](assets/bench-sci-jacobi-cpu32.svg)
  <figcaption><strong>Figure 22.</strong> 2D 5-point Jacobi PDE stencil (1,024 × 1,024 grid, 20 time steps, 32 cores). Parakeet <code>par</code> operators (13.31 ms) and NumPy slicing (19.52 ms) beat NumPy (36.65 ms) and PyTorch <code>conv2d</code> (64.68 ms), while parallel Numba leads (2.92 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Exponential moving average parallel scan on 32-core CPU](assets/bench-sci-ema-cpu32.svg)
  <figcaption><strong>Figure 23.</strong> Exponential moving average (10,000,000 float32 samples, 32 cores). Parakeet's Law 4 parallel affine scan (14.56 ms) parallelizes a first-order IIR recurrence across all 32 cores—1.87× faster than Numba 1T (27.27 ms) and 4.01× faster than native float32 SciPy <code>lfilter</code> (58.42 ms).</figcaption>
</figure>

<figure markdown="span">
  ![K-means Lloyd iteration on 32-core CPU](assets/bench-sci-kmeans-cpu32.svg)
  <figcaption><strong>Figure 24.</strong> K-means Lloyd step (200,000 × 32 points, K = 64 centroids, 32 cores). Parakeet NumPy (19.15 ms) runs 3.03× faster than scikit-learn KMeans (57.98 ms), 8.29× faster than NumPy (158.8 ms), and 12.8× faster than PyTorch (245.0 ms), behind parallel Numba (9.49 ms).</figcaption>
</figure>

| Workload (32-core CPU) | Parakeet (best) | Parakeet (secondary style) | Numba (parallel / 1T) | Other baselines |
|---|---:|---:|---:|---:|
| Black-Scholes (`2M` float64) | **4.49 ms** (NumPy) | 4.83 ms (comprehension) | **2.33 ms** (parallel) / 105.6 ms (1T) | NumPy `205.0 ms`; PyTorch `1,460 ms` |
| Mandelbrot (`1,024²`, 100 iters) | **3.58 ms** (comprehension) | 3.75 ms (par operators) / 95.24 ms (loop, 1T) | 6.04 ms (parallel) / 82.46 ms (1T) | NumPy `1,495 ms` |
| Direct N-body (`4,096` bodies) | **2.99 ms** (par operators) | 25.33 ms (NumPy) | **1.90 ms** (parallel) | PyTorch `361.6 ms`; NumPy `947.4 ms` |
| 2D Jacobi stencil (`1,024²`, 20 steps) | **13.31 ms** (par operators) | 19.52 ms (NumPy) | **2.92 ms** (parallel) | NumPy `36.65 ms`; PyTorch `64.68 ms` |
| EMA scan (`10M` float32) | **14.56 ms** (parallel scan) | 37.00 ms (1T) | 27.27 ms (1T) | SciPy `lfilter` `58.42 ms` |
| K-means Lloyd (`200K × 32`, `K=64`) | **19.15 ms** (NumPy) | - | **9.49 ms** (parallel) | scikit-learn `57.98 ms`; NumPy `158.8 ms`; PyTorch `245.0 ms` |

---

## Bioinformatics and structural biology (32-core CPU)

Each bioinformatics workload compares both **naive/idiomatic** Python
implementations (textbook 2-row DP, direct loops, list comprehensions) and
**optimized** Parakeet implementations (64-bit Myers bit-parallel, tiled POPCNT,
fused multi-channel scatter, SSHash + delta-map) against C/C++/Cython genomics
and cheminformatics libraries (`rapidfuzz`, `edlib`, `parasail`, `Biopython`,
`Biotite`, `RDKit`, `minimap2`) as well as Numba, PyTorch, SciPy, and NumPy.
See [Bioinformatics](bioinformatics.md) for side-by-side source code.

<figure markdown="span">
  ![Myers 64-bit edit distance latency on 32-core CPU](assets/bench-bio-myers-cpu32.svg)
  <figcaption><strong>Figure 25.</strong> Exact Levenshtein edit distance (1,000 × 256 bp, 32 cores, log scale). Parakeet Myers (0.927 ms) runs 6.3× faster than C++ <code>rapidfuzz</code> SIMD (5.81 ms) and 8.2× faster than <code>edlib</code> (7.64 ms), behind parallel Numba Myers (0.174 ms); naive 2-row DP in Parakeet lands at 8.52 ms.</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment latency on 32-core CPU](assets/bench-bio-gotoh-cpu32.svg)
  <figcaption><strong>Figure 26.</strong> Affine-gap Gotoh global alignment (200 × 128 bp, 32 cores, log scale). Parakeet score-only (1.14 ms) and full traceback + RLE CIGAR (1.74 ms) run 6.0× faster than C SIMD <code>parasail</code> (10.47 ms), 7.7× faster than Biopython C (13.45 ms), and 16.1× faster than Biotite (28.03 ms), behind parallel score-only Numba (0.483 ms).</figcaption>
</figure>

<figure markdown="span">
  ![SSHash long-read RNA mapping latency on 32-core CPU](assets/bench-bio-rna-cpu32.svg)
  <figcaption><strong>Figure 27.</strong> Long-read RNA mapping (1.57 Mbp across 30 isoforms, 32 cores, log scale). Parakeet SSHash + delta-map reaches 1,126 Mbp/s (1.39 ms) on 32 cores and 154 Mbp/s (10.17 ms) on 1 core vs. <code>minimap2</code> (<code>mappy</code>) at 16.1 Mbp/s multithreaded (97.7 ms) and 1.0 Mbp/s single-threaded (1,506 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search latency on 32-core CPU](assets/bench-bio-tanimoto-cpu32.svg)
  <figcaption><strong>Figure 28.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds, 32 cores, log scale). Parakeet tiled (53.34 ms) and even a naive 1T loop (69.82 ms) beat C++ RDKit (329.6 ms) and SciPy <code>cdist jaccard</code> (7,379 ms), while parallel Numba leads (1.83 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on 32-core CPU](assets/bench-bio-kabsch-cpu32.svg)
  <figcaption><strong>Figure 29.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms, 32 cores, log scale). Parakeet comprehension (0.967 ms) and <code>par.map</code> (1.22 ms) beat PyTorch batched SVD (9.35 ms, 9.7× faster), Biotite (29.64 ms, 30.6×), and NumPy (29.89 ms, 30.9×).</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup latency on 32-core CPU](assets/bench-bio-pileup-cpu32.svg)
  <figcaption><strong>Figure 30.</strong> Single-pass 6-channel BAM alignment pileup (2,000,000 alignments, 32 cores). Parakeet naive 1T loop (22.73 ms) and fused scatter (23.58–24.03 ms) beat PyTorch scatter (27.27 ms), NumPy 6× <code>bincount</code> (82.38 ms), and parallel Numba (95.04 ms), behind Numba 1T (10.12 ms).</figcaption>
</figure>

| Workload (32-core CPU) | Parakeet (optimized) | Parakeet (idiomatic / naive) | Specialist &amp; compiler baselines | Implementation |
|---|---:|---:|---:|---|
| Edit distance (`1,000 × 256 bp`) | **0.927 ms** (Myers, 32T) / 5.13 ms (1T) | 8.52 ms (naive DP, 32T) | Numba parallel `0.174 ms`; `rapidfuzz` `5.81 ms`; `edlib` `7.64 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| Affine-gap Gotoh (`200 × 128 bp`) | **1.74 ms** (traceback, 32T) / 22.90 ms (1T) | **1.14 ms** (score-only, 32T) | Numba parallel `0.483 ms` (score-only); `parasail` `10.47 ms`; Biopython `13.45 ms`; Biotite `28.03 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| Long-read RNA (`1.57 Mbp`, 30 isoforms) | **1.39 ms** (`1,126 Mbp/s`, 32T) | 10.17 ms (`154 Mbp/s`, 1T) | `minimap2` (`mappy`) `97.66 ms` (`16.1 Mbp/s`, MT) / `1,506 ms` (1T) | [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/master/examples/patro_longread_rna.py) |
| 2048-bit Tanimoto 1-NN (`256 × 8,192`) | **53.34 ms** (tiled, 32T) / 64.74 ms (1T) | 69.82 ms (naive loop, 1T) | Numba parallel `1.83 ms`; RDKit C++ `329.6 ms`; SciPy `cdist` `7,379 ms` | [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |
| Batched Kabsch 3D RMSD (`2,000 × 128` CA) | **0.967 ms** (comprehension) / **1.22 ms** (`par.map`) | 14.05 ms (naive loop, 1T) | PyTorch SVD `9.35 ms`; Biotite `29.64 ms`; NumPy `29.89 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| 6-channel BAM pileup (`2M` alignments) | **23.58 ms** (scatter, 1T) / 24.03 ms (32T) | **22.73 ms** (naive loop, 1T) | Numba 1T `10.12 ms`; PyTorch scatter `27.27 ms`; NumPy `82.38 ms`; Numba parallel `95.04 ms` | [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |

---

## Hardware, methodology, and raw data

### Environments

* **NVIDIA A100 GPU:** NVIDIA A100-SXM4-40GB on Google Colab, GPU-resident
  `float32` inputs (TF32 Tensor Cores enabled where noted), explicit CUDA
  synchronization before and after every replicate, `n = 21` kernel replicates
  and `n = 20` training steps.
* **32-core CPU:** 32-core x86_64 Linux worker (Modal, `cpu=(32, 32)`, `32 GiB`
  container memory, Python 3.12, NumPy 2.5), `32` threads, `n = 11` replicates
  for the array, scientific, and bioinformatics suites (`n = 3–5` for slow
  baselines) and `n = 9` replicates for GBDT tree training.

### Fairness and verification notes

* Every benchmark arm is verified against a reference implementation (exact
  index equality for 1-NN, edit distance, and split finding; tight numerical
  tolerances for reductions, attention, scientific kernels, and training
  losses). First-call compile times are measured separately and excluded from
  warmed medians.
* On Gotoh alignment, Biopython `PairwiseAligner.score()` and the Numba parallel
  arm compute scores only, whereas Parakeet's `gotoh_global_align`, Biotite
  `align_optimal`, and `parasail.nw_trace_striped_16` compute full traceback
  tables (Parakeet's score-only `gotoh_score_naive` is plotted alongside it).
* On Black-Scholes option pricing, Parakeet, NumPy, and Numba evaluate the same
  Abramowitz &amp; Stegun polynomial CDF approximation, while PyTorch uses its
  native `torch.erf` kernel.
* On long-read RNA mapping, `minimap2` (`mappy`) performs full splice-aware
  seed-chain-align over transcriptome references, whereas Parakeet's
  `patro_longread_rna` implements lightweight SSHash k-mer pseudoalignment and
  delta-map coverage—an intentionally apples-to-oranges throughput contrast
  showing why pseudoalignment is 67× faster than full alignment.
* On Kabsch 3D RMSD, Biotite converts coordinates to `float32`, while Parakeet,
  PyTorch, and NumPy compute in `float64`.
* On `edlib`, `rapidfuzz`, `parasail`, and `RDKit`, part of Parakeet's speedup
  comes from batching all queries inside one GIL-free compiled loop instead of
  crossing the Python-to-C boundary once per read or compound.
* On CPU, Parakeet's pairwise fold uses an `8 KiB` (`16 × 128` float32) score
  tile per active strip; on GPU, it uses a `16 KiB` shared-memory tile per block
  and `O(Q · #tiles)` partial winners rather than an `O(Q · R)` distance matrix.

### Raw JSON downloads

* **NVIDIA A100:**
  [large-scale](assets/colab-a100-large.json) ·
  [release-scale](assets/colab-a100-release.json) ·
  [nanoGPT suite](assets/colab-a100-nanogpt.json) ·
  [PTX vs. NVRTC vs. nvcc](assets/colab-a100-nanogpt-compilers.json) ·
  [pairwise scaling](assets/colab-a100-pairwise.json)
* **32-core CPU:**
  [array suite](assets/modal-cpu32-release.json) ·
  [GBDT trees](assets/modal-cpu32-trees.json) ·
  [scientific suite](assets/modal-cpu32-scientific.json) ·
  [bioinformatics suite](assets/modal-cpu32-bio.json)
* **Earlier baselines:**
  [24-core EPYC array](assets/colab-epyc24-release.json) ·
  [24-core EPYC bio](assets/colab-epyc24-bio.json) ·
  [L4 forward suite](assets/colab-l4-0dcb7d5.json) ·
  [L4 nanoGPT](assets/colab-l4-nanogpt.json) ·
  [A10G pairwise](assets/gpu-pairwise-fold.json) ·
  [Apple M1 Pro bio](assets/bio-benchmarks-m1pro.json) ·
  [1.0.0 Modal A10](assets/modal-alpha-comparison.json)

### Runnable code and reproduction

| Suite / Workload | Runnable code | Repro command |
|---|---|---|
| Release &amp; large-scale cross-framework suite | [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py) | `python -m benchmarks.release_comparison array out.json --scale large --tensor-cores` |
| nanoGPT GPU &amp; CUDA compiler suite | [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/nanogpt_bench.py) | `python -m benchmarks.nanogpt_bench --device cuda --compare-cuda-compilers` |
| Scientific computing (Numba suite) | [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py) | `python -m benchmarks.scientific_suite --threads 32 --json out.json` |
| Bioinformatics head-to-head suite | [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/bio_head_to_head.py) | `python -m benchmarks.bio_head_to_head --threads 32 --json out.json` |
| GBDT decision-tree benchmark | [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/tree_models.py) | `python -m benchmarks.tree_models --threads 32 --json out.json` |
| GPU exact 1-NN pairwise fold scaling | [`benchmarks/gpu_pairwise_fold.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/gpu_pairwise_fold.py) | `python -m benchmarks.gpu_pairwise_fold` |
| Modal 32-core CPU runner | [`tools/modal_cpu32_bench.py`](https://github.com/iskandr/parakeet/blob/master/tools/modal_cpu32_bench.py) | `modal run tools/modal_cpu32_bench.py` |
| Regenerate all single-panel SVG figures | [`tools/gen_benchmark_figures.py`](https://github.com/iskandr/parakeet/blob/master/tools/gen_benchmark_figures.py) | `python tools/gen_benchmark_figures.py` |

---

## Earlier hardware baselines

Earlier measurements from **24-core AMD EPYC 7B13**, **NVIDIA L4 + 4-thread
CPU**, **Apple M1 Pro (10 cores)**, and the original **1.0.0 Modal NVIDIA A10**
release are preserved below for longitudinal continuity.

### 24-core AMD EPYC 7B13

<figure markdown="span">
  ![CPU exact 1-NN search latency on 24-core AMD EPYC](assets/bench-1nn-cpu-epyc24.svg)
  <figcaption><strong>Figure 31.</strong> CPU exact 1-NN search (1,024 × 4,096 × 32, float32) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian RBF regression latency on 24-core AMD EPYC](assets/bench-rbf-cpu-epyc24.svg)
  <figcaption><strong>Figure 32.</strong> CPU Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT histogram split latency on 24-core AMD EPYC](assets/bench-split-cpu-epyc24.svg)
  <figcaption><strong>Figure 33.</strong> CPU GBDT histogram split (262,144 × 256 bins) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

### NVIDIA L4 &amp; 4-thread CPU

<figure markdown="span">
  ![GPU exact 1-NN search latency on NVIDIA L4](assets/bench-1nn-gpu-l4.svg)
  <figcaption><strong>Figure 34.</strong> GPU exact 1-NN search latency (1,024 × 4,096 × 32, float32) on NVIDIA L4 across 21 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![CPU exact 1-NN search latency on 4 threads](assets/bench-1nn-cpu.svg)
  <figcaption><strong>Figure 35.</strong> CPU exact 1-NN search latency (1,024 × 4,096 × 32, float32) on 4 threads across 11 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![GPU Gaussian kernel regression latency on NVIDIA L4](assets/bench-rbf-gpu-l4.svg)
  <figcaption><strong>Figure 36.</strong> GPU Gaussian / RBF kernel regression latency (1,024 × 4,096 × 32, float32) on NVIDIA L4 across 21 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian kernel regression latency on 4 threads](assets/bench-rbf-cpu.svg)
  <figcaption><strong>Figure 37.</strong> CPU Gaussian / RBF kernel regression latency (1,024 × 4,096 × 32, float32) on 4 threads across 11 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![GPU exact 1-NN latency scaling from 1,024 to 16,384 references on NVIDIA L4](assets/bench-scaling-1nn-latency.svg)
  <figcaption><strong>Figure 38.</strong> Exact 1-NN GPU latency scaling from 1,024 to 16,384 references (Q = 1,024, D = 32) on NVIDIA L4: tiled pairwise fold vs. 1.0.0 materialized baseline.</figcaption>
</figure>

<figure markdown="span">
  ![GBDT histogram and best-split latency on NVIDIA L4](assets/bench-gbdt-l4.svg)
  <figcaption><strong>Figure 39.</strong> GBDT gradient/Hessian histogram accumulation and best-split latency (262,144 × 256 bins) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Causal self-attention latency on NVIDIA L4](assets/bench-attn-l4.svg)
  <figcaption><strong>Figure 40.</strong> Causal self-attention latency (4 × 512 × 64, float32) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Linear cross-entropy latency on NVIDIA L4](assets/bench-cce-l4.svg)
  <figcaption><strong>Figure 41.</strong> Linear cross-entropy latency (512 × 128 × 2,048, float32) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Small nanoGPT training step times on NVIDIA L4](assets/bench-nanogpt-small-l4.svg)
  <figcaption><strong>Figure 42.</strong> Small nanoGPT training step latency (B=16, T=64, C=128, L=2, H=4; forward + backward + Adam) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Medium nanoGPT training step times on NVIDIA L4](assets/bench-nanogpt-med-l4.svg)
  <figcaption><strong>Figure 43.</strong> Medium nanoGPT training step latency (B=32, T=128, C=256, L=4, H=4; forward + backward + Adam) on NVIDIA L4.</figcaption>
</figure>

### Bioinformatics (Apple M1 Pro, 10 cores)

<figure markdown="span">
  ![Myers 64-bit edit distance latency on Apple M1 Pro](assets/bench-bio-myers-m1pro.svg)
  <figcaption><strong>Figure 44.</strong> Myers 64-bit bit-vector edit distance (1,000 × 256 bp) on Apple M1 Pro (10 cores): Parakeet vs. edlib C++.</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment and traceback latency on Apple M1 Pro](assets/bench-bio-gotoh-m1pro.svg)
  <figcaption><strong>Figure 45.</strong> Affine-gap Gotoh global alignment with full traceback (200 × 128 bp) on Apple M1 Pro: Parakeet vs. Biopython C and Biotite Cython.</figcaption>
</figure>

<figure markdown="span">
  ![SSHash and delta-map long-read RNA mapping latency on Apple M1 Pro](assets/bench-bio-rna-m1pro.svg)
  <figcaption><strong>Figure 46.</strong> SSHash + delta-map long-read RNA mapping (3.01 Mbp across 80 human Ensembl isoforms) on Apple M1 Pro.</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search latency on Apple M1 Pro](assets/bench-bio-tanimoto-m1pro.svg)
  <figcaption><strong>Figure 47.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds) on Apple M1 Pro: Parakeet vs. RDKit C++.</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on Apple M1 Pro](assets/bench-bio-kabsch-m1pro.svg)
  <figcaption><strong>Figure 48.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms) on Apple M1 Pro: Parakeet vs. Biotite and NumPy.</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup latency on Apple M1 Pro](assets/bench-bio-pileup-m1pro.svg)
  <figcaption><strong>Figure 49.</strong> Single-pass 6-channel BAM alignment pileup (2M observations) on Apple M1 Pro: Parakeet fused IndexScatter vs. NumPy 6× bincount.</figcaption>
</figure>
