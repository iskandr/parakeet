# Benchmarks

Parakeet compiles idiomatic Python and NumPy into native multi-core CPU and GPU
code using algebraic fusion, cache- and shared-memory tiling, and automatic
differentiation. This page compares Parakeet head-to-head against both general
array compilers ([`torch.compile`](https://pytorch.org/docs/stable/generated/torch.compile.html),
[JAX `jit`](https://docs.jax.dev/en/latest/jit-compilation.html),
[Numba](https://numba.pydata.org/), [CuPy](https://cupy.dev/),
[NumPy](https://numpy.org/)) and domain-specific libraries
([pandas](https://pandas.pydata.org/),
[Faiss](https://github.com/facebookresearch/faiss),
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
(`4.33 ms`, **1.60×** faster than Numba parallel), and parallel EMA prefix scan
(`17.66 ms`, **1.79×** faster than Numba 1T and **4.31×** faster than SciPy
`lfilter`), and is **3.8×** faster than scikit-learn on K-means and **5.1–7.6×**
faster on GBDT trees.

[Jump to CPU &amp; scientific suites](#multi-core-cpu-workloads-32-core-cpu)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Bioinformatics &amp; Cold Compile Times</strong></div>

Parakeet runs **6.3×** faster than `rapidfuzz`, **8.8×** faster than `edlib`,
**7.3×** faster than `parasail`, **6.6×** faster than PyTorch SVD on Kabsch
RMSD, and **955 Mbp/s** on long-read RNA, while compiling **2–11× faster** than
parallel Numba on CPU and **1.6–4.8× faster** than JAX `jit` on A100 nanoGPT.

[Bioinformatics](#bioinformatics-and-structural-biology-32-core-cpu) · [Cold compile times](#cold-compile-times-first-call-vs-warmed-runtime)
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
7. [Tabular / pandas and idiomatic Python styles (Apple M1 Pro, 10 cores)](#tabular-pandas-and-idiomatic-python-styles-apple-m1-pro-10-cores)
8. [Cold compile times (first call vs. warmed runtime)](#cold-compile-times-first-call-vs-warmed-runtime)
9. [Hardware, methodology, and raw data](#hardware-methodology-and-raw-data)
10. [Earlier hardware baselines](#earlier-hardware-baselines)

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
  <figcaption><strong>Figure 3.</strong> Large-scale causal self-attention (4 × 16 × 4,096 × 64, float32) on NVIDIA A100. Parakeet online monoidal tiling with affine causal block skipping runs 2.68× faster than CuPy, trailing cuDNN SDPA and JAX jit.</figcaption>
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
  <figcaption><strong>Figure 17.</strong> Single depth-6 GBDT tree on a balanced 50,000 × 16 dataset (32 cores): Parakeet BFS→DFS (16.55 ms) and pure BFS (18.27 ms) run 4.6–5.1× faster than scikit-learn HistGB (84.93 ms), behind C++ XGBoost (4.76 ms) and LightGBM (5.42 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT tree training on skewed dataset, 32-core CPU](assets/bench-trees-skewed-cpu32.svg)
  <figcaption><strong>Figure 18.</strong> Single depth-6 GBDT tree on a skewed 50,000 × 16 dataset (32 cores): Parakeet pure BFS (8.80 ms) and BFS→DFS (9.03 ms) run 7.4–7.6× faster than scikit-learn HistGB (67.02 ms), just behind LightGBM (8.33 ms) and XGBoost (4.74 ms).</figcaption>
</figure>

| Implementation (`50,000 × 16`, 32 bins, depth 6) | Balanced dataset | Skewed dataset | Cold compile (`first_call_s`) |
|---|---:|---:|---:|
| [XGBoost](https://xgboost.readthedocs.io/) (`hist`, 1 tree) | **4.76 ms** | **4.74 ms** | 0.02 s |
| [LightGBM](https://lightgbm.readthedocs.io/) (1 tree) | **5.42 ms** | 8.33 ms | 0.05 s |
| **Parakeet (BFS→DFS, 32T)** | **16.55 ms** | **9.03 ms** | 1.12 s (`0.009 s` on skewed) |
| **Parakeet (pure BFS, 32T)** | **18.27 ms** | **8.80 ms** | 1.14 s (`0.009 s` on skewed) |
| Parakeet (BFS→DFS, 1T) | 28.69 ms | 12.89 ms | 1.12 s (`0.013 s` on skewed) |
| Parakeet (pure BFS, 1T) | 31.74 ms | 12.41 ms | 0.99 s (`0.012 s` on skewed) |
| [scikit-learn](https://scikit-learn.org/) (`HistGB`) | 84.93 ms | 67.02 ms | 0.15 s |

---

## Scientific computing (Numba benchmark suite, 32-core CPU)

Six classic scientific computing kernels commonly used to benchmark Numba and
array compilers (Black-Scholes option pricing, Mandelbrot fractal iteration,
direct `O(N²)` N-body forces, a 2D 5-point Jacobi PDE stencil, an exponential
moving average (EMA) recurrence, and a K-means Lloyd iteration), implemented in
[`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)
and timed on 32 cores against Numba (`@njit(parallel=True)` and 1T), NumPy,
SciPy, PyTorch, and scikit-learn.

<figure markdown="span">
  ![Black-Scholes option pricing on 32-core CPU](assets/bench-sci-blackscholes-cpu32.svg)
  <figcaption><strong>Figure 19.</strong> Black-Scholes European call pricing (2,000,000 float64 options, 32 cores). Parakeet NumPy (5.04 ms) and comprehension (5.66 ms) run 24–27× faster than NumPy (138.1 ms) and 18–20× faster than single-threaded Numba (102.8 ms), trailing parallel Numba (3.50 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Mandelbrot set on 32-core CPU](assets/bench-sci-mandelbrot-cpu32.svg)
  <figcaption><strong>Figure 20.</strong> Mandelbrot escape-time grid (1,024 × 1,024, 100 max iterations, 32 cores). Parakeet comprehension (4.33 ms) and <code>par</code> operators (4.37 ms) beat parallel Numba (6.94 ms, 1.60× faster) and vectorized NumPy (719.9 ms, 166× faster).</figcaption>
</figure>

<figure markdown="span">
  ![Direct N-body gravitational force on 32-core CPU](assets/bench-sci-nbody-cpu32.svg)
  <figcaption><strong>Figure 21.</strong> Direct N-body gravitational acceleration (4,096 bodies, 16.8M pairs, 32 cores). Parakeet <code>par</code> operators (3.36 ms) runs 111× faster than PyTorch (373.5 ms) and 350× faster than NumPy (1,175 ms), behind parallel Numba (2.18 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2D 5-point Jacobi stencil on 32-core CPU](assets/bench-sci-jacobi-cpu32.svg)
  <figcaption><strong>Figure 22.</strong> 2D 5-point Jacobi PDE stencil (1,024 × 1,024 grid, 20 time steps, 32 cores). Parakeet <code>par</code> operators (9.48 ms) and NumPy slicing (17.34 ms) beat NumPy (30.45 ms) and PyTorch <code>conv2d</code> (40.72 ms), while parallel Numba leads (2.14 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Exponential moving average parallel scan on 32-core CPU](assets/bench-sci-ema-cpu32.svg)
  <figcaption><strong>Figure 23.</strong> Exponential moving average (10,000,000 float32 samples, 32 cores). Parakeet's chunkwise parallel affine scan (17.66 ms) parallelizes a first-order IIR recurrence across all 32 cores: 1.79× faster than Numba 1T (31.64 ms) and 4.31× faster than native float32 SciPy <code>lfilter</code> (76.06 ms).</figcaption>
</figure>

<figure markdown="span">
  ![K-means Lloyd iteration on 32-core CPU](assets/bench-sci-kmeans-cpu32.svg)
  <figcaption><strong>Figure 24.</strong> K-means Lloyd step (200,000 × 32 points, K = 64 centroids, 32 cores). Parakeet NumPy (16.62 ms) runs 3.80× faster than scikit-learn KMeans (63.19 ms), 10.8× faster than NumPy (180.3 ms), and 17.4× faster than PyTorch (289.1 ms), behind parallel Numba (10.69 ms).</figcaption>
</figure>

| Workload (32-core CPU) | Parakeet (best) | Parakeet (secondary style) | Numba (parallel / 1T) | Other baselines |
|---|---:|---:|---:|---:|
| Black-Scholes (`2M` float64) | **5.04 ms** (NumPy) | 5.66 ms (comprehension) | **3.50 ms** (parallel) / 102.8 ms (1T) | NumPy `138.1 ms`; PyTorch `1,464 ms` |
| Mandelbrot (`1,024²`, 100 iters) | **4.33 ms** (comprehension) | 4.37 ms (par operators) / 97.91 ms (loop, 1T) | 6.94 ms (parallel) / 93.93 ms (1T) | NumPy `719.9 ms` |
| Direct N-body (`4,096` bodies) | **3.36 ms** (par operators) | 23.99 ms (NumPy) | **2.18 ms** (parallel) | PyTorch `373.5 ms`; NumPy `1,175 ms` |
| 2D Jacobi stencil (`1,024²`, 20 steps) | **9.48 ms** (par operators) | 17.34 ms (NumPy) | **2.14 ms** (parallel) | NumPy `30.45 ms`; PyTorch `40.72 ms` |
| EMA scan (`10M` float32) | **17.66 ms** (parallel scan) | 38.63 ms (1T) | 31.64 ms (1T) | SciPy `lfilter` `76.06 ms` |
| K-means Lloyd (`200K × 32`, `K=64`) | **16.62 ms** (NumPy) | - | **10.69 ms** (parallel) | scikit-learn `63.19 ms`; NumPy `180.3 ms`; PyTorch `289.1 ms` |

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
  <figcaption><strong>Figure 25.</strong> Exact Levenshtein edit distance (1,000 × 256 bp, 32 cores, log scale). Parakeet Myers (0.921 ms) runs 6.3× faster than C++ <code>rapidfuzz</code> SIMD (5.80 ms) and 8.8× faster than <code>edlib</code> (8.12 ms), behind parallel Numba Myers (0.273 ms); naive 2-row DP in Parakeet lands at 6.14 ms.</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment latency on 32-core CPU](assets/bench-bio-gotoh-cpu32.svg)
  <figcaption><strong>Figure 26.</strong> Affine-gap Gotoh global alignment (200 × 128 bp, 32 cores, log scale). Parakeet full traceback + RLE CIGAR (1.91 ms) runs 7.3× faster than C SIMD <code>parasail</code> (13.86 ms), 8.9× faster than Biopython C (16.93 ms), and 13.4× faster than Biotite (25.69 ms); score-only Parakeet reaches 1.31 ms, behind parallel score-only Numba (0.762 ms).</figcaption>
</figure>

<figure markdown="span">
  ![SSHash long-read RNA mapping latency on 32-core CPU](assets/bench-bio-rna-cpu32.svg)
  <figcaption><strong>Figure 27.</strong> Long-read RNA mapping (1.57 Mbp across 30 isoforms, 32 cores, log scale). Parakeet SSHash + delta-map reaches 955 Mbp/s (1.64 ms) on 32 cores and 151 Mbp/s (10.39 ms) on 1 core vs. <code>minimap2</code> (<code>mappy</code>) at 13.2 Mbp/s multithreaded (119.1 ms) and 1.1 Mbp/s single-threaded (1,438 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search latency on 32-core CPU](assets/bench-bio-tanimoto-cpu32.svg)
  <figcaption><strong>Figure 28.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds, 32 cores, log scale). Parakeet tiled (34.49 ms) and even a naive 1T loop (74.37 ms) beat C++ RDKit (332.2 ms) and SciPy <code>cdist jaccard</code> (8,614 ms), while parallel Numba leads (2.37 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on 32-core CPU](assets/bench-bio-kabsch-cpu32.svg)
  <figcaption><strong>Figure 29.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms, 32 cores, log scale). Parakeet comprehension (1.33 ms) and <code>par.map</code> (1.54 ms) beat PyTorch batched SVD (8.80 ms, 6.6× faster), NumPy (33.16 ms, 25.0×), and Biotite (33.22 ms, 25.0×).</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup latency on 32-core CPU](assets/bench-bio-pileup-cpu32.svg)
  <figcaption><strong>Figure 30.</strong> Single-pass 6-channel BAM alignment pileup (2,000,000 alignments, 32 cores). Parakeet fused scatter 1T (25.61 ms), naive 1T loop (26.87 ms), and 32T scatter (31.06 ms) beat PyTorch scatter (42.46 ms), NumPy 6× <code>bincount</code> (49.41 ms), and parallel Numba (116.3 ms), behind Numba 1T (9.53 ms).</figcaption>
</figure>

| Workload (32-core CPU) | Parakeet (optimized) | Parakeet (idiomatic / naive) | Specialist &amp; compiler baselines | Implementation |
|---|---:|---:|---:|---|
| Edit distance (`1,000 × 256 bp`) | **0.921 ms** (Myers, 32T) / 4.72 ms (1T) | 6.14 ms (naive DP, 32T) | Numba parallel `0.273 ms`; `rapidfuzz` `5.80 ms`; `edlib` `8.12 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| Affine-gap Gotoh (`200 × 128 bp`) | **1.91 ms** (traceback, 32T) / 18.23 ms (1T) | **1.31 ms** (score-only, 32T) | Numba parallel `0.762 ms` (score-only); `parasail` `13.86 ms`; Biopython `16.93 ms`; Biotite `25.69 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| Long-read RNA (`1.57 Mbp`, 30 isoforms) | **1.64 ms** (`955 Mbp/s`, 32T) | 10.39 ms (`151 Mbp/s`, 1T) | `minimap2` (`mappy`) `119.1 ms` (`13.2 Mbp/s`, MT) / `1,438 ms` (1T) | [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/master/examples/patro_longread_rna.py) |
| 2048-bit Tanimoto 1-NN (`256 × 8,192`) | **34.49 ms** (tiled, 32T) / 66.46 ms (1T) | 74.37 ms (naive loop, 1T) | Numba parallel `2.37 ms`; RDKit C++ `332.2 ms`; SciPy `cdist` `8,614 ms` | [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |
| Batched Kabsch 3D RMSD (`2,000 × 128` CA) | **1.33 ms** (comprehension) / **1.54 ms** (`par.map`) | 14.66 ms (naive loop, 1T) | PyTorch SVD `8.80 ms`; NumPy `33.16 ms`; Biotite `33.22 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| 6-channel BAM pileup (`2M` alignments) | **25.61 ms** (scatter, 1T) / 31.06 ms (32T) | **26.87 ms** (naive loop, 1T) | Numba 1T `9.53 ms`; PyTorch scatter `42.46 ms`; NumPy `49.41 ms`; Numba parallel `116.3 ms` | [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |

---

## Tabular / pandas and idiomatic Python styles (Apple M1 Pro, 10 cores) {#tabular-pandas-and-idiomatic-python-styles-apple-m1-pro-10-cores}

One goal of Parakeet is that you should not have to rewrite readable Python into
a custom DSL to get parallel native code. The benchmarks below test two sides of
that goal on an Apple M1 Pro (10 CPU cores, `pandas 2.3.3`, `NumPy 2.4.4`,
`SciPy 1.17.1`):

1. **Tabular pipelines ([`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py)):**
   Passing real `pandas.DataFrame` and `pandas.Series` objects (as well as
   `parakeet.pandas` objects) straight into `@par.jit`, with no separate
   compiler backend for pandas.
2. **Writing style comparisons ([`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)):**
   Writing the same algorithm as NumPy broadcasting (`_numpy`), a Python list
   comprehension (`_comp`), explicit parallel operators (`_par`), a wrapped
   SciPy call (`_scipy`), or a plain sequential `for` loop (`_loop`).

### Tabular / pandas and Pythonic DNA filtering

<figure markdown="span">
  ![Filter and GroupBy 4-agg latency on Apple M1 Pro](assets/bench-pandas-groupby-m1pro.svg)
  <figcaption><strong>Figure 31.</strong> Filter + GroupBy 4-agg (500,000 rows, 64 groups: sum, mean, std, count) on Apple M1 Pro (10 cores). With dynamic group discovery (<code>groupby("dept")</code>, matching pandas semantics), <code>parakeet.pandas</code> runs 1.84× faster than eager pandas (4.10 ms vs. 7.54 ms), and direct <code>pd.DataFrame</code> ingest runs 1.29× faster (5.85 ms). Passing a dense integer-code hint (<code>groupby("dept", 64)</code>) skips key sorting and reaches 1.46 ms (5.2× faster) in <code>parakeet.pandas</code> and 0.917 ms (8.2× faster) in NumPy + scatter style.</figcaption>
</figure>

<figure markdown="span">
  ![Left Join, Sort, and Top-50 latency on Apple M1 Pro](assets/bench-pandas-join-m1pro.svg)
  <figcaption><strong>Figure 32.</strong> Keyed left join + computed column + top-50 (200,000 fact rows joined to 1,024 dimension rows carrying a variable-length string column) on Apple M1 Pro. <code>parakeet.pandas</code> (6.79 ms) and direct <code>pd.DataFrame</code> ingest (7.75 ms) both edge out eager pandas (8.14 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Time-series feature pipeline latency on Apple M1 Pro](assets/bench-pandas-timeseries-m1pro.svg)
  <figcaption><strong>Figure 33.</strong> Time-series feature pipeline (500,000 rows: <code>rolling(20).mean()</code>, <code>ewm(alpha=0.1).mean()</code>, <code>pct_change(1)</code>, and <code>isin({100.0, 105.0, 110.0})</code>) on Apple M1 Pro. Both direct <code>pd.Series</code> (1.92 ms) and <code>parakeet.pandas</code> (2.27 ms) run 13.7–16.2× faster than eager pandas (31.2 ms) because rolling means compile to parallel per-window maps and exponential moving averages compile to multi-core parallel affine scans.</figcaption>
</figure>

<figure markdown="span">
  ![Idiomatic GC-content latency on Apple M1 Pro](assets/bench-pandas-gc-m1pro.svg)
  <figcaption><strong>Figure 34.</strong> DNA GC-content over 10,000,000 bases on Apple M1 Pro. A compiled 1T loop (1.73 ms), a 256-byte <code>par.Alphabet</code> lookup table (1.77 ms), and a plain Python set comprehension (<code>[ch in {"G", "C"} for ch in seq]</code>, 2.07 ms) all run 3.0–3.6× faster than NumPy broadcasting (6.28 ms).</figcaption>
</figure>

| Workload (Apple M1 Pro, 10 cores) | Parakeet (`parakeet.pandas` / native) | Parakeet (other arm) | Baseline (`pandas` / `NumPy`) | Cold compile (`first_call_s`) |
|---|---:|---:|---:|---:|
| Filter + GroupBy 4-Agg (`500k` rows, 64 groups) | **4.10 ms** (dynamic keys) / **1.46 ms** (dense) / **0.917 ms** (NumPy + scatter) | **5.85 ms** (direct `pd.DataFrame`, dynamic) | 7.54 ms (`pandas`) | `0.43–0.45 s` (`parakeet.pandas`), `0.74 s` (NumPy + scatter), `0.011 s` (reused binary) |
| Left Join + Sort + Top-50 (`200k` rows, string col) | **6.79 ms** (`parakeet.pandas`) | **7.75 ms** (direct `pd.DataFrame`) | 8.14 ms (`pandas`) | `0.49 s` (`parakeet.pandas`), `0.44 s` (direct `pd.DataFrame`) |
| Time-Series Rolling + EWM + Returns (`500k` rows) | **2.27 ms** (`parakeet.pandas`) | **1.92 ms** (direct `pd.Series`) | 31.2 ms (`pandas`) | `0.35 s` (`parakeet.pandas`), `0.002 s` (reused binary) |
| Idiomatic GC-Content (`10M` DNA bases) | **1.77 ms** (`Alphabet`) / **2.07 ms** (set comp) | **1.73 ms** (1T loop) | 6.28 ms (`NumPy`) | `0.26–0.29 s` |

Look at the `first_call_s` column for direct `pandas.DataFrame` GroupBy
(`0.011 s`) and direct `pandas.Series` time series (`0.002 s`): because
Parakeet converts incoming `pandas` objects into the same internal `DataFrame`
and `Series` record types (via the Arrow C Data Interface for `DataFrame` and
zero-copy NumPy buffers for `pandas 2.3.3` `Series`), they reuse the already
compiled binary without recompiling. On the left join, the pandas object string
column imports through Arrow with `int32` string offsets whereas
`RaggedArray.from_sequences` uses `int64` offsets, so Parakeet compiles a
separate specialization once (`0.44 s`).

### How coding style affects speed in Parakeet

Newcomers often ask whether they have to learn Parakeet-specific operators to
get good performance. The table below measures every idiomatic style in
[`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)
on the same Apple M1 Pro (10 cores, cold disk cache, 11 warmed replicates):

* **`_numpy`:** standard NumPy array expressions and broadcasting.
* **`_comp`:** plain Python list comprehensions (`[f(x) for x in xs]`), which Parakeet lifts into parallel elementwise or indexed loops.
* **`_par` / `_scipy`:** explicit `par.map` / `par.parfor` / `par.allpairs` or `parakeet.scipy.signal.lfilter`.
* **Plain `for` loop (`_loop` / `ema_scan`):** ordinary Python `for` loops compiled to native C; when a loop is an affine recurrence (like EMA), Parakeet automatically parallelizes it across all cores as a parallel prefix scan.

| Workload (Apple M1 Pro, 10 cores) | Comprehension (`_comp`) | NumPy style (`_numpy`) | Explicit `par.*` / `parakeet.scipy` | Plain `for` loop | Reference baseline |
|---|---:|---:|---:|---:|---:|
| Black-Scholes (`2M` float64) | **5.61 ms** | 6.27 ms | **5.61 ms** (`par.map`) | 39.96 ms (1T) | PyTorch `18.91 ms`; NumPy `55.78 ms` |
| Mandelbrot (`1,024²`, 100 iters) | **10.42 ms** | - | 11.38 ms (`par.allpairs`) | 73.25 ms (1T) | NumPy `389.3 ms` |
| Direct N-Body (`4,096` bodies) | **9.28 ms** | 10.11 ms | **4.34 ms** (`par.parfor`) | 24.10 ms (1T) | PyTorch `33.64 ms`; NumPy `462.5 ms` |
| 2D Jacobi (`1,024²`, 20 steps) | 6.68 ms | 5.15 ms | **2.18 ms** (`par.parfor`) | 4.80 ms (1T) | NumPy `16.47 ms`; PyTorch `38.11 ms` |
| EMA Scan (`10M` float32) | - | - | **3.65 ms** (`parakeet.scipy.signal.lfilter`) | **3.75 ms** (auto-parallel scan) / 20.26 ms (1T) | SciPy `lfilter` `38.99 ms` |
| K-Means Lloyd (`200K × 32`, `K=64`) | **20.70 ms** | **20.71 ms** | - | 135.1 ms (1T) | PyTorch `15.48 ms`; sklearn `30.19 ms`; NumPy `59.49 ms` |

Across Black-Scholes, N-body, and K-means, plain Python list comprehensions
match or beat NumPy-style broadcasting inside `@par.jit` and run **2.9–50×
faster** than eager NumPy (and on Mandelbrot, a 2D comprehension beats NumPy by
**37×**). On 2D Jacobi, the comprehension (`6.68 ms`) allocates a fresh interior
grid each step while `par.parfor` (`2.18 ms`) and the 1T loop (`4.80 ms`) update
the double-buffered grid in place. On EMA filtering, both a plain Python `for`
loop (`3.75 ms`) and `parakeet.scipy.signal.lfilter` (`3.65 ms`) run
**10.4–10.7× faster** than real SciPy `lfilter` (`38.99 ms`) via Parakeet's
parallel affine scan.

---

## Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

Every steady-state timing above excludes compilation (warmed medians after a
cold first call). To show the upfront compilation cost separately, every suite
logs cold first-call time (`compile_s` / `first_call_s`) starting from an
isolated empty cache (`PARAKEET_CACHE_DIR` cleared per stage on CPU, cleared
disk cache on GPU).

Three architectural properties dominate cold compile latency:

1. **Shape polymorphism on CPU:** Parakeet specializes per `(rank, dtype, layout)`
   ([Specialization](internals.md#1-specialization)) rather than baking static
   array lengths into the binary, so a typical CPU kernel compiles once in
   **0.2–0.7 s** and reuses that binary in **2–10 ms** when input shapes change
   (`256 × 3 → 1,024 × 32` or balanced → skewed GBDT). By contrast, PyKeOps
   invokes a C++ compiler for each distinct feature dimension (`4.7–5.7 s` per
   shape).
2. **System C compiler vs. LLVM JIT on CPU:** Parakeet emits compact C and
   invokes `clang`/`gcc`, compiling **1.6–11.4× faster** than Numba's parallel
   LLVM pipeline across the scientific and bioinformatics suites (with the
   notable exception of Kabsch 3×3 SVD at `4.62 s`, where Parakeet compiles a
   full unrolled Jacobi SVD from Python instead of calling precompiled LAPACK).
3. **Analytic tiling vs. XLA autotuning on GPU:** On A100 nanoGPT, Parakeet's
   analytic schedules compile the entire forward + backward + Adam step in
   **8.4–27.1 s**, close to `torch.compile` (`5.4–18.7 s`) and **1.6–4.8× faster**
   than JAX `jit` (`20.7–79.9 s`), where XLA spends tens of seconds autotuning
   Triton GEMM tiles to reach its faster warmed step time.

<figure markdown="span">
  ![Cold compile time on NVIDIA A100 for small nanoGPT](assets/bench-compile-nanogpt-small-a100.svg)
  <figcaption><strong>Figure 35.</strong> Cold first-call compile time on NVIDIA A100 for small nanoGPT (16 × 64 × 128 × 2L; forward + backward + Adam). Parakeet TF32 compiles in 8.4 s (vs. 5.4 s for <code>torch.compile</code> TF32, 20.7 s for JAX TF32, and 63.4 s for JAX FP32).</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on NVIDIA A100 for medium nanoGPT](assets/bench-compile-nanogpt-med-a100.svg)
  <figcaption><strong>Figure 36.</strong> Cold first-call compile time on NVIDIA A100 for medium nanoGPT (32 × 128 × 256 × 4L). Parakeet functional TF32 compiles in 19.8 s (vs. 14.0–18.7 s for <code>torch.compile</code>, 31.4 s for JAX TF32, and 79.9 s for JAX FP32).</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time and shape reuse on 32-core CPU array kernels](assets/bench-compile-cpu32-array.svg)
  <figcaption><strong>Figure 37.</strong> Cold first-call compile time and shape reuse on 32-core CPU array kernels. Parakeet compiles once per <code>(rank, dtype)</code> (0.25–0.54 s) and hits cache in 2–5 ms when resizing from <code>256×1024×3</code> to <code>1024×4096×32</code>, whereas PyKeOps recompiles C++ for each feature dimension (4.75–5.69 s). <em>Note:</em> Numba is also shape-polymorphic; its 0.55–0.96 s second-shape times in this JSON reflect a fresh <code>@njit</code> adapter closure per benchmark call rather than shape-triggered recompilation.</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on 32-core CPU scientific suite](assets/bench-compile-cpu32-scientific.svg)
  <figcaption><strong>Figure 38.</strong> Cold first-call compile time on the 32-core CPU scientific suite (fresh cache per stage). Parakeet's fastest style compiles in 0.23–0.59 s across all six workloads, 1.6–6.0× faster than Numba (0.45–3.54 s).</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on 32-core CPU bioinformatics suite](assets/bench-compile-cpu32-bio.svg)
  <figcaption><strong>Figure 39.</strong> Cold first-call compile time on the 32-core CPU bioinformatics suite (fresh cache per stage). Parakeet compiles 2.3–11.4× faster than parallel Numba on Myers edit distance (0.66 vs. 3.80 s), Gotoh (0.69 vs. 1.79 s), Tanimoto (0.51 vs. 1.14 s), and BAM pileup (0.40 vs. 4.55 s; Numba 1T: 0.41 s). On Kabsch 3D SVD (no Numba arm), Parakeet compiles its unrolled 3×3 SVD in 4.62 s.</figcaption>
</figure>

| Suite &amp; Workload | Parakeet cold compile | Comparator cold compile | Warmed speedup / tradeoff |
|---|---:|---:|---|
| A100 nanoGPT Small (`L=2`, TF32 / FP32) | **8.4 s** / **13.3 s** | `torch.compile` `5.4 s` / `15.2 s`; JAX `20.7 s` / `63.4 s` | JAX `2.7–2.9×` faster warmed step, `2.5–4.8×` slower compile |
| A100 nanoGPT Medium (`L=4`, TF32 / FP32) | **19.8 s** / **24.7 s** | `torch.compile` `15.4 s` / `18.7 s`; JAX `31.4 s` / `79.9 s` | JAX `2.2–2.3×` faster warmed step, `1.6–3.2×` slower compile |
| 32-core CPU 1-NN (`256×3 → 1024×32`) | **0.54 s → 0.002 s** (hit) | PyKeOps `4.75 s → 5.59 s`; Numba `1.00 s` (fresh closure `0.55 s`) | Shape-polymorphic reuse vs. PyKeOps; faster warmed than both |
| 32-core CPU RBF (`256×3 → 1024×32`) | **0.25 s → 0.005 s** (hit) | PyKeOps `4.76 s → 5.69 s`; Numba `1.48 s` (fresh closure `0.96 s`) | Shape-polymorphic reuse vs. PyKeOps; Parakeet leads warmed (`2.93 ms`) |
| 32-core CPU Scientific (6 kernels) | **0.23–0.59 s** | Numba `0.45–3.54 s` | `1.6–6.0×` faster compile; faster warmed on Mandelbrot &amp; EMA |
| 32-core CPU Bio (4 Numba-compared kernels) | **0.40–0.69 s** | Numba parallel `1.14–4.55 s` (1T pileup `0.41 s`) | `2.3–11.4×` faster compile; Numba faster warmed on Myers/Gotoh/Tanimoto |
| 32-core CPU Kabsch 3D SVD (`2,000 × 128`) | 4.62 s (`comp`) / 5.48 s (`map`) | NumPy / Biotite / PyTorch `0.04–0.05 s` (precompiled LAPACK) | Compiles full 3×3 SVD; `6.6–25×` faster once warmed |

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
* **Apple M1 Pro (10-core CPU):** arm64 macOS, Python 3.14, NumPy 2.4.4, pandas
  2.3.3, SciPy 1.17.1, `10` threads, cold `PARAKEET_CACHE_DIR` per suite,
  `n = 11` replicates (`n = 3–5` for slow baselines and 1T loops in the
  scientific style suite).

### Fairness and verification notes

* Every benchmark arm is verified against a reference implementation (exact
  index equality for 1-NN, edit distance, and split finding; tight numerical
  tolerances for reductions, attention, scientific kernels, tabular pipelines,
  and training losses). First-call compile times are measured separately and
  excluded from warmed medians.
* On the tabular/pandas suite, `Parakeet (direct pd.DataFrame)` includes
  per-call Arrow C Data Interface ingest (including UTF-8 packing of pandas
  object string columns on the join), `Parakeet (direct pd.Series)` uses
  zero-copy NumPy buffer ingest on `pandas 2.3.3`, and `pandas (eager)` runs
  single-threaded Cython/NumPy operations. On GroupBy,
  `Parakeet (pandas, dynamic keys)` and `Parakeet (direct pd.DataFrame)` both
  call `groupby("dept")` to discover and sort unique keys dynamically just like
  pandas, whereas `Parakeet (pandas, dense keys)` (`groupby("dept", 64)`) and
  `Parakeet (NumPy + scatter)` take advantage of known dense `0..63` codes (and
  `df[df["active"]]` filters all three columns while the NumPy + scatter arm
  filters only `dept` and `salary`).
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
  delta-map coverage, an intentionally apples-to-oranges throughput contrast
  showing why pseudoalignment is 72× faster than full alignment.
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
* **Apple M1 Pro (10-core CPU):**
  [tabular / pandas suite](assets/pandas-suite-m1pro.json) ·
  [scientific idiomatic styles](assets/scientific-idioms-m1pro.json) ·
  [bioinformatics suite](assets/bio-benchmarks-m1pro.json)
* **Earlier baselines:**
  [24-core EPYC array](assets/colab-epyc24-release.json) ·
  [24-core EPYC bio](assets/colab-epyc24-bio.json) ·
  [L4 forward suite](assets/colab-l4-0dcb7d5.json) ·
  [L4 nanoGPT](assets/colab-l4-nanogpt.json) ·
  [A10G pairwise](assets/gpu-pairwise-fold.json) ·
  [1.0.0 Modal A10](assets/modal-alpha-comparison.json)

### Runnable code and reproduction

| Suite / Workload | Runnable code | Repro command |
|---|---|---|
| Release &amp; large-scale cross-framework suite | [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py) | `python -m benchmarks.release_comparison array out.json --scale large --tensor-cores` |
| nanoGPT GPU &amp; CUDA compiler suite | [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/nanogpt_bench.py) | `python -m benchmarks.nanogpt_bench --device cuda --compare-cuda-compilers` |
| Scientific computing (Numba suite) | [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py) | `python -m benchmarks.scientific_suite --threads 32 --json out.json` |
| Tabular / pandas &amp; Pythonic idioms suite | [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py) | `python -m benchmarks.pandas_suite --threads 10 --json out.json` |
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
  <figcaption><strong>Figure 40.</strong> CPU exact 1-NN search (1,024 × 4,096 × 32, float32) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian RBF regression latency on 24-core AMD EPYC](assets/bench-rbf-cpu-epyc24.svg)
  <figcaption><strong>Figure 41.</strong> CPU Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT histogram split latency on 24-core AMD EPYC](assets/bench-split-cpu-epyc24.svg)
  <figcaption><strong>Figure 42.</strong> CPU GBDT histogram split (262,144 × 256 bins) on 24-core AMD EPYC 7B13.</figcaption>
</figure>

### NVIDIA L4 &amp; 4-thread CPU

<figure markdown="span">
  ![GPU exact 1-NN search latency on NVIDIA L4](assets/bench-1nn-gpu-l4.svg)
  <figcaption><strong>Figure 43.</strong> GPU exact 1-NN search latency (1,024 × 4,096 × 32, float32) on NVIDIA L4 across 21 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![CPU exact 1-NN search latency on 4 threads](assets/bench-1nn-cpu.svg)
  <figcaption><strong>Figure 44.</strong> CPU exact 1-NN search latency (1,024 × 4,096 × 32, float32) on 4 threads across 11 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![GPU Gaussian kernel regression latency on NVIDIA L4](assets/bench-rbf-gpu-l4.svg)
  <figcaption><strong>Figure 45.</strong> GPU Gaussian / RBF kernel regression latency (1,024 × 4,096 × 32, float32) on NVIDIA L4 across 21 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian kernel regression latency on 4 threads](assets/bench-rbf-cpu.svg)
  <figcaption><strong>Figure 46.</strong> CPU Gaussian / RBF kernel regression latency (1,024 × 4,096 × 32, float32) on 4 threads across 11 warmed replicates.</figcaption>
</figure>

<figure markdown="span">
  ![GPU exact 1-NN latency scaling from 1,024 to 16,384 references on NVIDIA L4](assets/bench-scaling-1nn-latency.svg)
  <figcaption><strong>Figure 47.</strong> Exact 1-NN GPU latency scaling from 1,024 to 16,384 references (Q = 1,024, D = 32) on NVIDIA L4: tiled pairwise fold vs. 1.0.0 materialized baseline.</figcaption>
</figure>

<figure markdown="span">
  ![GBDT histogram and best-split latency on NVIDIA L4](assets/bench-gbdt-l4.svg)
  <figcaption><strong>Figure 48.</strong> GBDT gradient/Hessian histogram accumulation and best-split latency (262,144 × 256 bins) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Causal self-attention latency on NVIDIA L4](assets/bench-attn-l4.svg)
  <figcaption><strong>Figure 49.</strong> Causal self-attention latency (4 × 512 × 64, float32) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Linear cross-entropy latency on NVIDIA L4](assets/bench-cce-l4.svg)
  <figcaption><strong>Figure 50.</strong> Linear cross-entropy latency (512 × 128 × 2,048, float32) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Small nanoGPT training step times on NVIDIA L4](assets/bench-nanogpt-small-l4.svg)
  <figcaption><strong>Figure 51.</strong> Small nanoGPT training step latency (B=16, T=64, C=128, L=2, H=4; forward + backward + Adam) on NVIDIA L4.</figcaption>
</figure>

<figure markdown="span">
  ![Medium nanoGPT training step times on NVIDIA L4](assets/bench-nanogpt-med-l4.svg)
  <figcaption><strong>Figure 52.</strong> Medium nanoGPT training step latency (B=32, T=128, C=256, L=4, H=4; forward + backward + Adam) on NVIDIA L4.</figcaption>
</figure>

### Bioinformatics (Apple M1 Pro, 10 cores)

<figure markdown="span">
  ![Myers 64-bit edit distance latency on Apple M1 Pro](assets/bench-bio-myers-m1pro.svg)
  <figcaption><strong>Figure 53.</strong> Myers 64-bit bit-vector edit distance (1,000 × 256 bp) on Apple M1 Pro (10 cores): Parakeet vs. edlib C++.</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment and traceback latency on Apple M1 Pro](assets/bench-bio-gotoh-m1pro.svg)
  <figcaption><strong>Figure 54.</strong> Affine-gap Gotoh global alignment with full traceback (200 × 128 bp) on Apple M1 Pro: Parakeet vs. Biopython C and Biotite Cython.</figcaption>
</figure>

<figure markdown="span">
  ![SSHash and delta-map long-read RNA mapping latency on Apple M1 Pro](assets/bench-bio-rna-m1pro.svg)
  <figcaption><strong>Figure 55.</strong> SSHash + delta-map long-read RNA mapping (3.01 Mbp across 80 human Ensembl isoforms) on Apple M1 Pro.</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search latency on Apple M1 Pro](assets/bench-bio-tanimoto-m1pro.svg)
  <figcaption><strong>Figure 56.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds) on Apple M1 Pro: Parakeet vs. RDKit C++.</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on Apple M1 Pro](assets/bench-bio-kabsch-m1pro.svg)
  <figcaption><strong>Figure 57.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms) on Apple M1 Pro: Parakeet vs. Biotite and NumPy.</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup latency on Apple M1 Pro](assets/bench-bio-pileup-m1pro.svg)
  <figcaption><strong>Figure 58.</strong> Single-pass 6-channel BAM alignment pileup (2M observations) on Apple M1 Pro: Parakeet fused <code>IndexScatter</code> vs. NumPy 6× <code>bincount</code>.</figcaption>
</figure>
