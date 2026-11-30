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

Every chart below reports warmed medians alongside individual replicates and
IQR. The summary table lists the fastest valid comparator first alongside
Parakeet's best style so wins and gaps are equally visible:

| Suite &amp; Hardware | Fastest comparator(s) | Parakeet (best style) | Tradeoff / context |
|---|---|---|---|
| [Large-scale GPU (A100)](#gpu-workloads-nvidia-a100) | `torch.compile`/`Faiss`/`PyKeOps`/SDPA lead all 5 (`3.28–21.79 ms`) | `3.70–28.85 ms` (Linear CE `151.7 ms`) | Parakeet avoids `137 GB` pair matrices (where CuPy OOMs) and beats JAX on 1-NN/RBF; Linear CE has uncoalesced vocab loads |
| [nanoGPT training (A100)](#end-to-end-nanogpt-training-nvidia-a100) | JAX `jit` TF32 (`1.72 / 6.05 ms`), `torch.compile` TF32 (`3.68 / 6.16 ms`) | `5.03 / 13.93 ms` (TF32, zero cuBLAS) | Faster than PyTorch eager (`9.30 / 17.82 ms`) and compiles faster than JAX (`8.4–19.8 s` vs `20.7–31.4 s`), slower warmed than JAX and `torch.compile` |
| [32-core CPU arrays &amp; trees](#multi-core-cpu-workloads-32-core-cpu) | Faiss 1-NN (`0.648 ms`), Numba split (`0.139 ms`), XGBoost trees (`4.74–4.76 ms`) | RBF **2.93 ms** (leads), 1-NN `1.37 ms`, trees `8.80–16.55 ms` | Leads RBF; 4.6–7.6× faster than scikit-learn HistGB, behind XGBoost and LightGBM |
| [Scientific suite (32-core CPU)](#scientific-computing-numba-benchmark-suite-32-core-cpu) | Numba parallel leads 4/6 (BS `3.50`, N-body `2.18`, Jacobi `2.14`, K-means `10.69 ms`) | Leads 2/6: Mandelbrot **4.33 ms**, EMA **17.66 ms** | Compiles 1.6–6.0× faster than Numba; on 24-core Colab EPYC, Parakeet leads 4/6 (Mandelbrot, N-body, EMA, K-means) |
| [Bioinformatics (32-core &amp; 24-core EPYC)](#bioinformatics-and-structural-biology-32-core-cpu) | 32-core: Numba leads 4/6; 24-core EPYC (10 tasks): Numba leads pileup (`7.56 ms`) &amp; dihedrals (`0.591 ms`) | EPYC leads 8/10: Myers **0.645**, Gotoh **0.817**, contact map **0.925**, FASTQ 21-mers **102.3**, RNA-seq EM **8.07 ms** | Faster than `rapidfuzz`, `edlib`, `parasail`, `RDKit`, `Biotite`, and `SciPy cKDTree` on 6 matched tasks; 2 of the 8 leads compare in-memory pseudoalignment against full alignment (`minimap2`) / CLI disk I/O (`salmon`) |
| [Tabular / pandas &amp; `@par.record` (Colab 24T &amp; M1 Pro)](#tabular-pandas-and-idiomatic-python-styles) | Eager pandas leads Multi-Key GroupBy (`24.54` / `11.09 ms`); GroupBy `15.97` / `7.34`, TS `42.72` / `31.07`, `.str` PyArrow `16.98` / `13.54 ms` | Leads 10/11: GroupBy **1.98–8.14** / **1.36–3.89**, TS **1.74** / **1.95**, `.str` **1.15** / **0.958**, `@par.record` **0.319** / **0.163 ms** | Multi-core compiled `parakeet.pandas` and direct `pd.DataFrame`/`pd.Series` ingest vs. single-threaded eager pandas |
| [Diverse algorithms (24-core EPYC &amp; A100)](#diverse-algorithms-24-core-epyc-and-nvidia-a100) | EPYC: Numba leads 3/7 (PageRank `9.61`, LogReg `22.24`, Lorenz `45.11 ms`), JAX leads 2/7 (Bilateral `1.14`, Sinkhorn `71.96 ms`); A100: JAX leads 3/4 (`0.333–8.94 ms`) | EPYC leads 2/7: DTW **2.63 ms**, Viterbi **5.06 ms**; A100 leads Lorenz RK4 **1.806 ms** (Bilateral `0.567 ms`) | Beats SciPy CSR (`5.5×`), `scikit-image` (`18.8×`), SciPy Sinkhorn (`22.2×`), and PyTorch on 6/7 EPYC tasks; compiles `3.2–7.1×` faster than Numba |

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
5. [Scientific computing (Numba benchmark suite)](#scientific-computing-numba-benchmark-suite-32-core-cpu)
6. [Bioinformatics and structural biology (32-core CPU)](#bioinformatics-and-structural-biology-32-core-cpu)
7. [Tabular / pandas and idiomatic Python styles](#tabular-pandas-and-idiomatic-python-styles)
8. [Diverse algorithms (24-core EPYC and NVIDIA A100)](#diverse-algorithms-24-core-epyc-and-nvidia-a100)
9. [Cold compile times (first call vs. warmed runtime)](#cold-compile-times-first-call-vs-warmed-runtime)
10. [Hardware, methodology, and raw data](#hardware-methodology-and-raw-data)

Earlier baselines (24-core EPYC array/bio, NVIDIA L4, and Apple M1 Pro bio) are
kept on [Earlier hardware baselines](benchmarks-archive.md).

---

## GPU workloads (NVIDIA A100)

### Large-scale GPU workloads

At large problem sizes where materializing intermediate score matrices takes
tens of gigabytes, Parakeet's algebraic rewrites keep working sets in shared
memory and registers instead of HBM.

<figure markdown="span">
  ![Large-scale exact 1-NN search latency on NVIDIA A100](assets/bench-1nn-large-a100.svg)
  <figcaption><strong>Figure 1.</strong> Large-scale exact 1-NN search (16,384 × 65,536 × 32; 1.07 billion pairs) on NVIDIA A100. <code>torch.compile (cdist)</code> (6.73 ms) and Faiss (8.16 ms) lead; all four parallel Parakeet styles tie at 13.9 ms, ahead of PyKeOps (17.6 ms), PyTorch <code>cdist</code> (21.2 ms), <code>torch.compile</code> broadcast (33.0 ms), and JAX <code>jit</code> (64.9 ms), while CuPy OOMs (137.4 GB).</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale Gaussian RBF regression latency on NVIDIA A100](assets/bench-rbf-large-a100.svg)
  <figcaption><strong>Figure 2.</strong> Large-scale Gaussian / RBF kernel regression (16,384 × 65,536 × 32) on NVIDIA A100. PyKeOps leads (21.79 ms), followed by Parakeet (28.85 ms), <code>torch.compile</code> broadcast (42.56 ms), PyTorch <code>cdist</code> (46.28 ms), and JAX <code>jit</code> (73.50 ms). CuPy OOMs (137.4 GB) and <code>torch.compile (cdist)</code> fails the TF32 accuracy check (max abs err 0.007).</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale causal self-attention latency on NVIDIA A100](assets/bench-attn-large-a100.svg)
  <figcaption><strong>Figure 3.</strong> Large-scale causal self-attention (4 × 16 × 4,096 × 64, float32) on NVIDIA A100. cuDNN-backed PyTorch SDPA (6.59 ms) and JAX <code>jit</code> (14.89 ms) lead; Parakeet's online monoidal tiling (23.54 ms) avoids allocating the 8.6 GB score matrix and runs faster than CuPy (62.99 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale GBDT histogram split latency on NVIDIA A100](assets/bench-gbdt-large-a100.svg)
  <figcaption><strong>Figure 4.</strong> Large-scale GBDT gradient/Hessian histogram and best split (10,000,000 × 256 bins) on NVIDIA A100. JAX <code>jit</code> (3.41 ms) and <code>torch.compile</code> (3.45 ms) lead, with all four Parakeet styles close behind at 3.70–3.75 ms, ahead of CuPy (6.73 ms) and PyTorch <code>scatter_add</code> (6.75 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Large-scale linear cross-entropy latency on NVIDIA A100](assets/bench-cce-large-a100.svg)
  <figcaption><strong>Figure 5.</strong> Large-scale linear cross-entropy (4,096 × 512 × 65,536) on NVIDIA A100. <code>torch.compile</code> (3.28 ms), JAX <code>jit</code> (4.28 ms), PyTorch eager (6.19 ms), and CuPy (19.37 ms) are substantially faster via cuBLAS GEMM; Parakeet (151.71 ms) avoids the 1 GiB logit buffer but pays for uncoalesced scalar loads along the vocabulary matrix.</figcaption>
</figure>

| Workload (NVIDIA A100, TF32) | Parakeet (best / styles) | PyTorch eager / specialist | `torch.compile` | JAX `jit` | Specialist (`Faiss` / `PyKeOps`) | CuPy |
|---|---:|---:|---:|---:|---:|---:|
| Exact 1-NN (`16,384 × 65,536 × 32`) | 13.90 ms (all 4 styles `13.90–13.93`) | 21.22 ms (`cdist`) | **6.73 ms** (`cdist`) / 33.04 ms (bcast) | 64.90 ms | 8.16 ms (`Faiss`) / 17.60 ms (`KeOps`) | OOM (`137 GB`) |
| Gaussian RBF (`16,384 × 65,536 × 32`) | 28.85 ms (NumPy / helpers / par) | 46.28 ms (`cdist`) | 42.56 ms (bcast; `cdist` tol fail) | 73.50 ms | **21.79 ms** (`PyKeOps`) | OOM (`137 GB`) |
| Causal attention (`4 × 16 × 4,096 × 64`) | 23.54 ms (helpers / `23.58` NumPy) | **6.59 ms** (`SDPA`) | 6.75 ms (`SDPA`) | 14.89 ms | - | 62.99 ms |
| GBDT split (`10,000,000 × 256`) | 3.70 ms (all 4 styles `3.70–3.75`) | 6.75 ms (scatter) | 3.45 ms | **3.41 ms** | - | 6.73 ms |
| Linear CE (`4,096 × 512 × 65,536`) | 151.71 ms (0 logit buffer) | 6.19 ms (`cross_entropy`) | **3.28 ms** | 4.28 ms | - | 19.37 ms |

> **Style equivalence on GPU:** Every Parakeet spelling that lowers to tiled
> monoidal operators emits the same CUDA kernel and ties within measurement
> noise. Spellings that explicitly allocate a per-row intermediate inside an
> outer parallel loop (`rbf_regression_comp`, `causal_attention_par`,
> `cross_entropy_par`) are rejected under strict `--device cuda` dispatch rather
> than silently falling back to CPU.

### Release-scale GPU workloads

<figure markdown="span">
  ![Release-scale exact 1-NN search latency on NVIDIA A100](assets/bench-1nn-gpu-a100.svg)
  <figcaption><strong>Figure 6.</strong> Exact 1-NN search (1,024 × 4,096 × 32, float32) on NVIDIA A100. Faiss leads (0.168 ms), followed by Parakeet (NumPy, comprehension, nested <code>par.map</code>: 0.237–0.243 ms), ahead of <code>torch.compile</code>, PyTorch <code>cdist</code>, JAX <code>jit</code>, PyKeOps, and CuPy.</figcaption>
</figure>

<figure markdown="span">
  ![Release-scale Gaussian RBF regression latency on NVIDIA A100](assets/bench-rbf-gpu-a100.svg)
  <figcaption><strong>Figure 7.</strong> Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on NVIDIA A100. At this smaller size where the distance matrix fits in cache, CuPy, PyKeOps, PyTorch, and JAX run faster than Parakeet's tiled kernel.</figcaption>
</figure>

### Scaling exact 1-NN with reference count

Eliminating the materialized `Q × R` distance matrix changes both memory
scaling and GPU throughput. Both broadcasting NumPy and nested
[`par.map`](operators.md#map) compile to the same tiled pairwise fold with zero
host transfers and exact first-index tie/NaN semantics.

<figure markdown="span">
  ![GPU exact 1-NN pairwise fold scaling on NVIDIA A100](assets/bench-scaling-1nn-a100.svg)
  <figcaption><strong>Figure 8.</strong> Exact 1-NN GPU latency scaling from 1,024 to 16,384 references (Q = 1,024, D = 32) on NVIDIA A100: Parakeet's tiled pairwise fold vs. its untiled materialized baseline (206× speedup at R = 16,384).</figcaption>
</figure>

<figure markdown="span">
  ![GPU exact 1-NN global scratch memory scaling from 1,024 to 16,384 references](assets/bench-scaling-1nn-memory.svg)
  <figcaption><strong>Figure 9.</strong> Exact 1-NN global device scratch memory scaling from 1,024 to 16,384 references: 21× reduction (64 MiB down to 3.0 MiB + 16 KiB shared memory per block).</figcaption>
</figure>

| References (`Q = 1,024, D = 32`) | A100 Untiled | A100 Tiled (NumPy) | A100 Tiled (`par.map`) | L4 `1.0.0` | L4 Tiled (NumPy) | A10G Tiled (NumPy) | Untiled Scratch | Tiled Scratch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 8.234 ms | **0.236 ms** | 0.242 ms | 0.361 ms | **0.197 ms** | **0.135 ms** | 4 MiB | **192 KiB** |
| 4,096 | 25.199 ms | 0.245 ms | **0.244 ms** | 0.787 ms | **0.241 ms** | **0.190 ms** | 16 MiB | **768 KiB** |
| 16,384 | 100.270 ms | **0.486 ms** | 0.546 ms | 2.597 ms | **0.542 ms** | **0.458 ms** | 64 MiB | **3.0 MiB** |

---

## End-to-end nanoGPT training (NVIDIA A100)

Each step runs the full forward pass, reverse-mode backpropagation, and Adam
update (4 attention heads, median of 20 warmed steps). Parakeet compiles every
GEMM, attention, LayerNorm, and Adam kernel natively with **zero cuBLAS calls**.
Both JAX `jit` and `torch.compile` run faster in steady state via cuBLAS and
autotuned Triton/XLA GEMMs; Parakeet runs faster than PyTorch eager on both
sizes and compiles 1.6–4.8× faster than JAX.

<figure markdown="span">
  ![Small nanoGPT training step times on NVIDIA A100](assets/bench-nanogpt-small-a100.svg)
  <figcaption><strong>Figure 10.</strong> Small nanoGPT training step latency (B=16, T=64, C=128, L=2, H=4; forward + backward + Adam) on NVIDIA A100. JAX <code>jit</code> TF32 (1.72 ms) and <code>torch.compile</code> (3.61–3.80 ms) lead; Parakeet TF32 reaches 5.03 ms (functional) and 5.78 ms (<code>par.nn.Module</code>), ahead of PyTorch eager (9.30 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Medium nanoGPT training step times on NVIDIA A100](assets/bench-nanogpt-med-a100.svg)
  <figcaption><strong>Figure 11.</strong> Medium nanoGPT training step latency (B=32, T=128, C=256, L=4, H=4; forward + backward + Adam) on NVIDIA A100. JAX <code>jit</code> TF32 (6.05 ms) and <code>torch.compile</code> TF32 (6.16 ms) lead; Parakeet TF32 reaches 13.93 ms (functional) and 15.43 ms (<code>par.nn.Module</code>), ahead of PyTorch eager (17.82 ms).</figcaption>
</figure>

| Implementation (NVIDIA A100) | Small step (`L=2`) | Small cold compile | Medium step (`L=4`) | Medium cold compile |
|---|---:|---:|---:|---:|
| Parakeet (functional, TF32) | 5.03 ms | 8.4 s | 13.93 ms | 19.8 s |
| Parakeet (`par.nn.Module`, TF32) | 5.78 ms | 12.7 s | 15.43 ms | 27.1 s |
| Parakeet (functional, FP32) | 5.69 ms | 13.3 s | 26.98 ms | 24.7 s |
| Parakeet (host Adam, FP32) | 9.00 ms | 5.4 s | 56.70 ms | 16.3 s |
| PyTorch (eager, FP32) | 9.30 ms | **0.6 s** | 17.82 ms | **0.04 s** |
| `torch.compile` (FP32) | 3.61 ms | 15.2 s | 8.62 ms | 18.7 s |
| `torch.compile` (TF32) | 3.68 ms | 5.4 s | 6.16 ms | 15.4 s |
| `torch.compile` (SDPA, TF32) | 3.80 ms | 10.0 s | 7.28 ms | 14.0 s |
| JAX (`jit`, FP32) | 2.09 ms | 63.4 s | 12.22 ms | 79.9 s |
| JAX (`jit`, TF32) | **1.72 ms** | 20.7 s | **6.05 ms** | 31.4 s |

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
  <figcaption><strong>Figure 13.</strong> Direct PTX vs. NVRTC vs. standalone <code>nvcc -O3</code> (fresh cache, TF32) on medium nanoGPT (32 × 128 × 256 × 4L) on NVIDIA A100. NVRTC (13.66 ms) and <code>nvcc -O3</code> (13.68 ms) tie; direct PTX compiles 13.4% faster (23.4 s vs. 27.0 s) at 16.00 ms steady-state (~17% slower).</figcaption>
</figure>

| CUDA compiler backend (`cuda_compiler=`) | Small step (`L=2`) | Small compile (`#kernels`) | Medium step (`L=4`) | Medium compile (`#kernels`) |
|---|---:|---:|---:|---:|
| Parakeet (NVRTC, TF32) | 5.056 ms | **11.8 s** (`41` NVRTC) | **13.661 ms** | 27.0 s (`44` NVRTC) |
| Parakeet (`nvcc -O3`, TF32) | **5.015 ms** | 12.5 s (`41` `nvcc`) | 13.682 ms | 26.6 s (`44` `nvcc`) |
| Parakeet (direct PTX, TF32) | 5.041 ms | 14.5 s (`29` PTX / `12` NVRTC) | 15.999 ms | **23.4 s** (`32` PTX / `12` NVRTC) |

NVRTC and `nvcc -O3` share NVIDIA's `cicc` optimizer and land within 0.2% of
each other (`13.66` vs. `13.68 ms`). Direct PTX cuts cold medium-model compile
time by 13.4% (`27.0 → 23.4 s`) by bypassing C parsing and `cicc` for 32 of the
44 unique kernels, at the cost of ~17% slower steady-state speed on
memory-bound elementwise and reduction kernels.

---

## Multi-core CPU workloads (32-core CPU)

### Pairwise search, kernel regression, and histograms

Measured on a 32-core x86_64 Linux host (`32` threads, `n = 11` warmed
replicates) against Faiss, PyKeOps, Numba, SciPy, scikit-learn, PyTorch, and
NumPy.

<figure markdown="span">
  ![CPU exact 1-NN search latency on 32-core CPU](assets/bench-1nn-cpu-cpu32.svg)
  <figcaption><strong>Figure 14.</strong> CPU exact 1-NN search (1,024 × 4,096 × 32, float32) on 32 cores. Faiss leads (0.648 ms); all four parallel Parakeet styles tie at 1.37–1.52 ms, ahead of PyKeOps (1.72 ms), Numba parallel (2.54 ms), SciPy <code>cKDTree</code> (12.22 ms), scikit-learn (15.29 ms), PyTorch <code>cdist</code> (174.4 ms), and NumPy (203.1 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU Gaussian RBF regression latency on 32-core CPU](assets/bench-rbf-cpu-cpu32.svg)
  <figcaption><strong>Figure 15.</strong> CPU Gaussian / RBF kernel regression (1,024 × 4,096 × 32, float32) on 32 cores. Parakeet comprehension leads (2.93 ms), followed by Numba parallel (3.96 ms), Parakeet NumPy/helpers/par (4.03–4.24 ms), PyKeOps (4.23 ms), SciPy <code>cdist</code> (71.9 ms), PyTorch <code>cdist</code> (219.6 ms), and NumPy (261.5 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT histogram split latency on 32-core CPU](assets/bench-split-cpu-cpu32.svg)
  <figcaption><strong>Figure 16.</strong> CPU GBDT gradient/Hessian histogram accumulation and best split (262,144 × 256 bins) on 32 cores. Numba parallel (0.139 ms), Numba 1T (0.212 ms), and PyTorch scatter (0.367 ms) lead; Parakeet finishes in 0.462–0.618 ms, ahead of NumPy (0.636 ms).</figcaption>
</figure>

| Implementation (32-core CPU) | Exact 1-NN (`1024×4096×32`) | Gaussian RBF (`1024×4096×32`) | GBDT Split (`262,144×256`) |
|---|---:|---:|---:|
| Parakeet (par operators) | 1.371 ms | 4.243 ms | 0.558 ms |
| Parakeet (comprehension) | 1.499 ms | **2.932 ms** | 0.618 ms |
| Parakeet (NumPy) | 1.519 ms | 4.029 ms | 0.462 ms |
| Parakeet (nested `par.map` / helpers) | 1.521 ms | 4.175 ms | - |
| Parakeet (loop, 1T / fused split) | 319.572 ms | 834.151 ms | 0.541 ms |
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
  <figcaption><strong>Figure 17.</strong> Single depth-6 GBDT tree on a balanced 50,000 × 16 dataset (32 cores). C++ XGBoost (4.76 ms) and LightGBM (5.42 ms) lead; Parakeet BFS→DFS (16.55 ms) and pure BFS (18.27 ms) run 4.6–5.1× faster than scikit-learn HistGB (84.93 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT tree training on skewed dataset, 32-core CPU](assets/bench-trees-skewed-cpu32.svg)
  <figcaption><strong>Figure 18.</strong> Single depth-6 GBDT tree on a skewed 50,000 × 16 dataset (32 cores). XGBoost (4.74 ms) and LightGBM (8.33 ms) lead; Parakeet pure BFS (8.80 ms) and BFS→DFS (9.03 ms) land close to LightGBM and 7.4–7.6× faster than scikit-learn HistGB (67.02 ms).</figcaption>
</figure>

| Implementation (`50,000 × 16`, 32 bins, depth 6) | Balanced dataset | Skewed dataset | Cold compile (`first_call_s`) |
|---|---:|---:|---:|
| [XGBoost](https://xgboost.readthedocs.io/) (`hist`, 1 tree) | **4.76 ms** | **4.74 ms** | 0.02 s |
| [LightGBM](https://lightgbm.readthedocs.io/) (1 tree) | 5.42 ms | 8.33 ms | 0.05 s |
| Parakeet (BFS→DFS, 32T) | 16.55 ms | 9.03 ms | 1.12 s (`0.009 s` on skewed) |
| Parakeet (pure BFS, 32T) | 18.27 ms | 8.80 ms | 1.14 s (`0.009 s` on skewed) |
| Parakeet (BFS→DFS, 1T) | 28.69 ms | 12.89 ms | 1.12 s (`0.013 s` on skewed) |
| Parakeet (pure BFS, 1T) | 31.74 ms | 12.41 ms | 0.99 s (`0.012 s` on skewed) |
| [scikit-learn](https://scikit-learn.org/) (`HistGB`) | 84.93 ms | 67.02 ms | 0.15 s |

---

## Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

Six classic scientific computing kernels commonly used to benchmark Numba and
array compilers (Black-Scholes option pricing, Mandelbrot fractal iteration,
direct `O(N²)` N-body forces, a 2D 5-point Jacobi PDE stencil, an exponential
moving average (EMA) recurrence, and a K-means Lloyd iteration), implemented in
[`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)
and timed against Numba (`@njit(parallel=True)` and 1T), NumPy, SciPy, PyTorch,
and scikit-learn.

<figure markdown="span">
  ![Black-Scholes option pricing on 32-core CPU](assets/bench-sci-blackscholes-cpu32.svg)
  <figcaption><strong>Figure 19.</strong> Black-Scholes European call pricing (2,000,000 float64 options, 32 cores). Parallel Numba leads (3.50 ms), followed by Parakeet NumPy (5.04 ms) and comprehension (5.66 ms), ahead of Numba 1T (102.8 ms), NumPy (138.1 ms), and PyTorch (1,464 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Mandelbrot set on 32-core CPU](assets/bench-sci-mandelbrot-cpu32.svg)
  <figcaption><strong>Figure 20.</strong> Mandelbrot escape-time grid (1,024 × 1,024, 100 max iterations, 32 cores). Parakeet comprehension (4.33 ms) and <code>par</code> operators (4.37 ms) lead, ahead of parallel Numba (6.94 ms), Numba 1T (93.9 ms), Parakeet 1T loop (97.9 ms), and vectorized NumPy (719.9 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Direct N-body gravitational force on 32-core CPU](assets/bench-sci-nbody-cpu32.svg)
  <figcaption><strong>Figure 21.</strong> Direct N-body gravitational acceleration (4,096 bodies, 16.8M pairs, 32 cores). Parallel Numba leads (2.18 ms), followed by Parakeet <code>par</code> operators (3.36 ms) and Parakeet NumPy (23.99 ms), ahead of PyTorch (373.5 ms) and NumPy (1,175 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2D 5-point Jacobi stencil on 32-core CPU](assets/bench-sci-jacobi-cpu32.svg)
  <figcaption><strong>Figure 22.</strong> 2D 5-point Jacobi PDE stencil (1,024 × 1,024 grid, 20 time steps, 32 cores). Parallel Numba leads by 4.4× (2.14 ms); Parakeet <code>par</code> operators (9.48 ms) and NumPy slicing (17.34 ms) run faster than NumPy (30.45 ms) and PyTorch <code>conv2d</code> (40.72 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Exponential moving average parallel scan on 32-core CPU](assets/bench-sci-ema-cpu32.svg)
  <figcaption><strong>Figure 23.</strong> Exponential moving average (10,000,000 float32 samples, 32 cores). Parakeet's chunkwise parallel affine scan leads (17.66 ms), ahead of Numba 1T (31.64 ms), Parakeet 1T (38.63 ms), and native float32 SciPy <code>lfilter</code> (76.06 ms).</figcaption>
</figure>

<figure markdown="span">
  ![K-means Lloyd iteration on 32-core CPU](assets/bench-sci-kmeans-cpu32.svg)
  <figcaption><strong>Figure 24.</strong> K-means Lloyd step (200,000 × 32 points, K = 64 centroids, 32 cores). Parallel Numba leads (10.69 ms), followed by Parakeet NumPy (16.62 ms), scikit-learn KMeans (63.19 ms), NumPy (180.3 ms), and PyTorch (289.1 ms).</figcaption>
</figure>

| Workload (32-core CPU) | Parakeet (best) | Parakeet (secondary style) | Numba (parallel / 1T) | Other baselines |
|---|---:|---:|---:|---:|
| Black-Scholes (`2M` float64) | 5.04 ms (NumPy) | 5.66 ms (comprehension) | **3.50 ms** (parallel) / 102.8 ms (1T) | NumPy `138.1 ms`; PyTorch `1,464 ms` |
| Mandelbrot (`1,024²`, 100 iters) | **4.33 ms** (comprehension) | 4.37 ms (par operators) / 97.91 ms (loop, 1T) | 6.94 ms (parallel) / 93.93 ms (1T) | NumPy `719.9 ms` |
| Direct N-body (`4,096` bodies) | 3.36 ms (par operators) | 23.99 ms (NumPy) | **2.18 ms** (parallel) | PyTorch `373.5 ms`; NumPy `1,175 ms` |
| 2D Jacobi stencil (`1,024²`, 20 steps) | 9.48 ms (par operators) | 17.34 ms (NumPy) | **2.14 ms** (parallel) | NumPy `30.45 ms`; PyTorch `40.72 ms` |
| EMA scan (`10M` float32) | **17.66 ms** (parallel scan) | 38.63 ms (1T) | 31.64 ms (1T) | SciPy `lfilter` `76.06 ms` |
| K-means Lloyd (`200K × 32`, `K=64`) | 16.62 ms (NumPy) | - | **10.69 ms** (parallel) | scikit-learn `63.19 ms`; NumPy `180.3 ms`; PyTorch `289.1 ms` |

---

## Bioinformatics and structural biology (32-core CPU)

Each bioinformatics workload compares both idiomatic/naive Python
implementations (textbook 2-row DP, direct loops, list comprehensions) and
optimized Parakeet implementations (64-bit Myers bit-parallel, tiled POPCNT,
fused multi-channel scatter, SSHash + delta-map) against C/C++/Cython genomics
and cheminformatics libraries (`rapidfuzz`, `edlib`, `parasail`, `Biopython`,
`Biotite`, `RDKit`, `minimap2`) as well as Numba, PyTorch, SciPy, and NumPy.
See [Bioinformatics](bioinformatics.md) for side-by-side source code.

<figure markdown="span">
  ![Myers 64-bit edit distance latency on 32-core CPU](assets/bench-bio-myers-cpu32.svg)
  <figcaption><strong>Figure 25.</strong> Exact Levenshtein edit distance (1,000 × 256 bp, 32 cores, log scale). Parallel Numba Myers leads (0.273 ms), followed by Parakeet Myers (0.921 ms), Parakeet 1T (4.72 ms), C++ <code>rapidfuzz</code> SIMD (5.80 ms), Parakeet naive DP (6.14 ms), and <code>edlib</code> (8.12 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment latency on 32-core CPU](assets/bench-bio-gotoh-cpu32.svg)
  <figcaption><strong>Figure 26.</strong> Affine-gap Gotoh global alignment (200 × 128 bp, 32 cores, log scale). Parallel score-only Numba leads (0.762 ms), followed by score-only Parakeet (1.31 ms) and full traceback + RLE CIGAR Parakeet (1.91 ms), ahead of C SIMD <code>parasail</code> (13.86 ms), Biopython C (16.93 ms), and Biotite (25.69 ms).</figcaption>
</figure>

<figure markdown="span">
  ![SSHash long-read RNA mapping latency on 32-core CPU](assets/bench-bio-rna-cpu32.svg)
  <figcaption><strong>Figure 27.</strong> Long-read RNA mapping (1.57 Mbp across 30 isoforms, 32 cores, log scale). Parakeet SSHash + delta-map k-mer pseudoalignment reaches 955 Mbp/s (1.64 ms) on 32 cores and 151 Mbp/s (10.39 ms) on 1 core, contrasted against full splice-aware alignment in <code>minimap2</code> (<code>mappy</code>) at 13.2 Mbp/s multithreaded (119.1 ms) and 1.1 Mbp/s 1T (1,438 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search latency on 32-core CPU](assets/bench-bio-tanimoto-cpu32.svg)
  <figcaption><strong>Figure 28.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds, 32 cores, log scale). Parallel Numba leads by 14.5× (2.37 ms); Parakeet tiled (34.49 ms) and naive 1T loop (74.37 ms) run faster than C++ RDKit (332.2 ms) and SciPy <code>cdist jaccard</code> (8,614 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on 32-core CPU](assets/bench-bio-kabsch-cpu32.svg)
  <figcaption><strong>Figure 29.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms, 32 cores, log scale). Parakeet comprehension (1.33 ms) and <code>par.map</code> (1.54 ms) lead, ahead of PyTorch batched SVD (8.80 ms), Parakeet 1T loop (14.66 ms), NumPy (33.16 ms), and Biotite (33.22 ms).</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup latency on 32-core CPU](assets/bench-bio-pileup-cpu32.svg)
  <figcaption><strong>Figure 30.</strong> Single-pass 6-channel BAM alignment pileup (2,000,000 alignments, 32 cores). Single-threaded Numba leads (9.53 ms), followed by Parakeet 1T scatter (25.61 ms), naive 1T loop (26.87 ms), and 32T scatter (31.06 ms), ahead of PyTorch scatter (42.46 ms), NumPy 6× <code>bincount</code> (49.41 ms), and parallel Numba (116.3 ms).</figcaption>
</figure>

| Workload (32-core CPU) | Parakeet (optimized) | Parakeet (idiomatic / naive) | Specialist &amp; compiler baselines | Implementation |
|---|---:|---:|---:|---|
| Edit distance (`1,000 × 256 bp`) | 0.921 ms (Myers, 32T) / 4.72 ms (1T) | 6.14 ms (naive DP, 32T) | **Numba parallel 0.273 ms**; `rapidfuzz` `5.80 ms`; `edlib` `8.12 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| Affine-gap Gotoh (`200 × 128 bp`) | 1.91 ms (traceback, 32T) / 18.23 ms (1T) | 1.31 ms (score-only, 32T) | **Numba parallel 0.762 ms** (score-only); `parasail` `13.86 ms`; Biopython `16.93 ms`; Biotite `25.69 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| Long-read RNA (`1.57 Mbp`, 30 isoforms) | **1.64 ms** (`955 Mbp/s`, pseudoalign, 32T) | 10.39 ms (`151 Mbp/s`, 1T) | `minimap2` full align `119.1 ms` (MT) / `1,438 ms` (1T) | [`patro_longread_rna.py`](https://github.com/iskandr/parakeet/blob/master/examples/patro_longread_rna.py) |
| 2048-bit Tanimoto 1-NN (`256 × 8,192`) | 34.49 ms (tiled, 32T) / 66.46 ms (1T) | 74.37 ms (naive loop, 1T) | **Numba parallel 2.37 ms**; RDKit C++ `332.2 ms`; SciPy `cdist` `8,614 ms` | [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |
| Batched Kabsch 3D RMSD (`2,000 × 128` CA) | **1.33 ms** (comprehension) / 1.54 ms (`par.map`) | 14.66 ms (naive loop, 1T) | PyTorch SVD `8.80 ms`; NumPy `33.16 ms`; Biotite `33.22 ms` | [`bio_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py) |
| 6-channel BAM pileup (`2M` alignments) | 25.61 ms (scatter, 1T) / 31.06 ms (32T) | 26.87 ms (naive loop, 1T) | **Numba 1T 9.53 ms**; PyTorch scatter `42.46 ms`; NumPy `49.41 ms`; Numba parallel `116.3 ms` | [`bio_gallery.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py) |

### Extended bioinformatics &amp; read-processing comprehensions (24-core Colab EPYC)

Measured on a **24-core Colab AMD EPYC 7B13** (`24` threads, cold cache per
stage, `n = 11` replicates; `salmon 1.10.0`, `minimap2`/`mappy`, `Biotite`,
`Biopython`, `parasail`, `edlib`, `rapidfuzz`, `RDKit`, `Numba`, `PyTorch`,
`SciPy`, `NumPy`). Alongside the six core tasks above,
[`examples/bio_extended.py`](https://github.com/iskandr/parakeet/blob/master/examples/bio_extended.py)
adds four structural and genomics workloads exercising multiple Parakeet styles,
including ragged read-to-k-mer comprehensions and filtered triangular pair
comprehensions.

<figure markdown="span">
  ![Protein backbone Ramachandran dihedrals on 24-core EPYC](assets/bench-bio-ramachandran-epyc24.svg)
  <figcaption><strong>Figure 31.</strong> Protein backbone Ramachandran dihedral angles (500 proteins × 256 residues, 24-core Colab EPYC). Parallel Numba leads (0.591 ms); Parakeet comprehension (1.01 ms) and <code>par.parfor</code> (1.17 ms) run 8.7–10.1× faster than PyTorch (10.18 ms) and 29–34× faster than NumPy (34.40 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Protein C-alpha contact map on 24-core EPYC](assets/bench-bio-contact-epyc24.svg)
  <figcaption><strong>Figure 32.</strong> Protein C-alpha contact map (4,096 atoms, d &lt; 8 Å, 24-core Colab EPYC). Parakeet's compiled 3D cell list leads (0.925 ms), followed by the 4-line filtered triangular comprehension (2.01 ms) and parallel Numba O(N²) (2.89 ms), ahead of <code>par.filter_pairs</code> (4.15 ms), SciPy <code>cKDTree</code> (6.05 ms), Biotite <code>CellList</code> (7.39 ms), and SciPy <code>cdist</code> (100.4 ms).</figcaption>
</figure>

<figure markdown="span">
  ![FASTQ quality filter and canonical 21-mer counting on 24-core EPYC](assets/bench-bio-fastq-epyc24.svg)
  <figcaption><strong>Figure 33.</strong> FASTQ Q25 quality filtering + canonical 2-bit 21-mer counting (50,000 variable-length reads, ~7.5 Mbp, 24-core Colab EPYC). Parakeet rolling <code>parfor</code> (102.3 ms) and nested read-to-k-mer comprehension (120.2 ms) run 4.5–5.3× faster than parallel Numba (538.7 ms) and 37–43× faster than Biotite <code>KmerAlphabet</code> (4,404 ms).</figcaption>
</figure>

<figure markdown="span">
  ![RNA-seq transcript quantification on 24-core EPYC](assets/bench-bio-rnaseq-epyc24.svg)
  <figcaption><strong>Figure 34.</strong> RNA-seq transcript quantification (100,000 reads × 120 spliced isoforms, Pearson r &gt; 0.99 vs. ground truth, 24-core Colab EPYC). Parakeet's in-memory rolling equivalence-class + EM quantifier runs in 8.07 ms (72.2 ms 1T; 83.8 ms without EC collapsing), contrasted against full CLI <code>salmon quant</code> (236.8 ms, which includes FASTQ disk I/O, selective alignment, and writing <code>quant.sf</code>) and <code>minimap2</code> (<code>mappy</code>) + EM (2,205 ms).</figcaption>
</figure>

| Workload (24-core Colab EPYC) | Parakeet (fastest) | Parakeet (other styles) | Fastest comparator / baselines | Cold compile (Parakeet) |
|---|---:|---:|---:|---:|
| Edit distance (`1,000 × 256 bp`) | **0.645 ms** (Myers, 24T) | 4.20 ms (1T) / 8.63 ms (naive DP) | `rapidfuzz` `4.80`; Numba `5.99`; `edlib` `6.78 ms` | `0.14–0.29 s` |
| Affine-gap Gotoh (`200 × 128 bp`) | **0.817 ms** (score-only) | 1.50 ms (traceback, 24T) / 15.86 ms (1T) | Numba `6.00`; `parasail` `11.97`; Biopython `14.20`; Biotite `22.77 ms` | `0.23–0.44 s` |
| 2048-bit Tanimoto 1-NN (`256 × 8,192`) | **7.04 ms** (tiled, 24T) | 51.89 ms (1T) / 65.90 ms (naive loop) | Numba `8.99`; RDKit `262.9`; SciPy `cdist` `7,381 ms` | `0.17–1.90 s` |
| Batched Kabsch 3D RMSD (`2,000 × 128`) | **0.831 ms** (`par.map`) | 0.943 ms (`comp`) / 11.41 ms (loop, 1T) | PyTorch SVD `8.90`; Biotite `24.54`; NumPy `29.08 ms` | `1.16–1.84 s` |
| 6-channel BAM pileup (`2M` reads) | 19.06 ms (loop, 1T) | 24.68 ms (scatter, 1T) / 25.16 ms (24T) | **Numba 1T 7.56 ms**; Numba par `13.88`; PyTorch `17.37`; NumPy `36.14 ms` | `0.04–0.24 s` |
| Long-read RNA (`1.57 Mbp`, 30 isoforms) | **0.993 ms** (`1,579 Mbp/s`, 24T) | 8.87 ms (`177 Mbp/s`, 1T) | `minimap2` full align `94.86 ms` (MT) / `1,245 ms` (1T) | `0.39–0.44 s` |
| Backbone Ramachandran (`500 × 256`) | 1.01 ms (`comp`) | 1.17 ms (`parfor`) / 4.85 ms (`NumPy`) / 10.73 ms (1T) | **Numba par 0.591 ms**; PyTorch `10.18`; NumPy `34.40 ms` | `0.18–1.75 s` |
| C-alpha contact map (`4,096` atoms, `8 Å`) | **0.925 ms** (cell list) | 2.01 ms (filtered `comp`) / 4.15 ms (`filter_pairs`) / 14.74 ms (1T) | Numba `2.89`; SciPy `cKDTree` `6.05`; Biotite `CellList` `7.39`; SciPy `cdist` `100.4 ms` | `0.19–0.69 s` |
| FASTQ Q25 + canonical 21-mers (`50k` reads) | **102.3 ms** (rolling `parfor`) | 120.2 ms (read `comp`) / 587.6 ms (1T) | Numba par `538.7`; Biotite `KmerAlphabet` `4,404 ms` | `0.46–0.88 s` |
| RNA-seq EM quant (`100k` reads × 120 tx) | **8.07 ms** (rolling EC + EM, 24T) | 72.17 ms (1T) / 83.81 ms (k-mer + EM) | `salmon quant` CLI `236.8 ms` (incl. disk I/O); `minimap2` + EM `2,205 ms` | `0.52–0.65 s` |

---

## Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

The benchmarks below compare two dimensions across both a **24-core Colab AMD
EPYC 7B13** (`pandas 2.2.3`, Numba installed) and an **Apple M1 Pro** (10 cores,
`pandas 2.3.3`, no Numba):

1. **Tabular pipelines ([`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py)):**
   Passing real `pandas.DataFrame` and `pandas.Series` objects (and
   `parakeet.pandas` objects) directly into `@par.jit` vs. single-threaded eager
   `pandas`.
2. **Writing style comparisons ([`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)):**
   Writing the same kernel as NumPy broadcasting (`_numpy`), a Python list
   comprehension (`_comp`), explicit parallel operators (`_par`),
   `parakeet.scipy.signal.lfilter` (`_scipy`), or a plain `for` loop (`_loop`).

### Tabular / pandas, `@par.record` objects, and Pythonic DNA filtering

Measured on both a **24-core Colab AMD EPYC 7B13** (24 threads, pandas 2.2.3 +
PyArrow) and an **Apple M1 Pro** (10 threads, pandas 2.3.3 + PyArrow) across 11
workloads in [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py).
All Parakeet arms compile pure-Python `parakeet.pandas` and `@par.record`
classes onto core array primitives; direct `pd.DataFrame` and `pd.Series` arms
include per-call boundary conversion. Eager `pandas` leads on two-key GroupBy
via its C hash table (and beats the direct `pd.DataFrame` ingest arm on M1 Pro
Left Join and `merge_asof`); `parakeet.pandas` leads on single-key GroupBy,
joins, time-series windows, string `.str` ops, cleaning/ranking, `cut` binning,
`@par.record` objects, and GC-content.

<figure markdown="span">
  ![Filter and GroupBy 4-agg latency on 24-core EPYC](assets/bench-pandas-groupby-epyc24.svg)
  <figcaption><strong>Figure 35.</strong> Filter + GroupBy 4-agg (500,000 rows, 64 groups: sum, mean, std, count) on 24-core Colab EPYC. NumPy + scatter leads (1.37 ms), followed by dense <code>groupby("dept", 64)</code> (1.98 ms) and <code>SeriesGroupBy .agg</code> (2.08 ms); dynamic <code>groupby("dept")</code> runs in 8.14 ms (10.28 ms via direct <code>pd.DataFrame</code>) vs. 15.97 ms in eager pandas.</figcaption>
</figure>

<figure markdown="span">
  ![Multi-key GroupBy latency on 24-core EPYC](assets/bench-pandas-multikey-epyc24.svg)
  <figcaption><strong>Figure 36.</strong> Multi-key GroupBy (<code>df.groupby(["dept", "region"]).agg(...)</code>, 500,000 rows, 512 groups) on 24-core Colab EPYC. Eager pandas leads (24.54 ms) via its C hash table, ahead of Parakeet's sort-based radix encoding (26.11 ms in <code>parakeet.pandas</code>, 30.90 ms via direct <code>pd.DataFrame</code>).</figcaption>
</figure>

<figure markdown="span">
  ![merge_asof backward join latency on 24-core EPYC](assets/bench-pandas-asof-epyc24.svg)
  <figcaption><strong>Figure 37.</strong> Time-series <code>merge_asof(..., direction="backward")</code> + slippage calculation (200,000 trades × 200,000 quotes) on 24-core Colab EPYC. <code>parakeet.pandas</code> leads (2.39 ms), followed by direct <code>pd.DataFrame</code> (4.46 ms) and eager <code>pd.merge_asof</code> (5.34 ms).</figcaption>
</figure>

<figure markdown="span">
  ![EWM mean/std and expanding windows latency on 24-core EPYC](assets/bench-pandas-ewm-epyc24.svg)
  <figcaption><strong>Figure 38.</strong> <code>ewm(span=19).mean()</code>, <code>ewm(span=19).std()</code>, <code>expanding().mean()</code>, and <code>expanding().max()</code> (500,000 rows) on 24-core Colab EPYC. Direct <code>pd.Series</code> (4.03 ms) and <code>parakeet.pandas</code> (4.03 ms) run 6.4× faster than eager pandas (25.77 ms).</figcaption>
</figure>

<figure markdown="span">
  ![String .str pipeline latency on 24-core EPYC](assets/bench-pandas-str-epyc24.svg)
  <figcaption><strong>Figure 39.</strong> Vectorized string <code>.str</code> pipeline (200,000 strings: <code>len</code>, <code>startswith</code>, <code>contains</code>, <code>upper</code>) on 24-core Colab EPYC. <code>parakeet.pandas</code> (1.15 ms) and zero-copy Arrow <code>pd.Series</code> (1.33 ms) run 12.8–14.8× faster than pandas PyArrow strings (16.98 ms) and 85–99× faster than pandas Python-object strings (113.69 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Clean, clip, between, and rank latency on 24-core EPYC](assets/bench-pandas-clean-rank-epyc24.svg)
  <figcaption><strong>Figure 40.</strong> Null-aware cleaning and ranking (200,000 rows, 10% nulls: <code>ffill().fillna(0.0)</code>, <code>clip</code>, <code>between</code>, and average-tie <code>rank()</code>) on 24-core Colab EPYC. Direct nullable <code>pd.Series Float64</code> (5.80 ms) and <code>parakeet.pandas</code> (6.46 ms) run 4.1–4.5× faster than eager pandas (26.23 ms).</figcaption>
</figure>

<figure markdown="span">
  ![cut binning and GroupBy latency on 24-core EPYC](assets/bench-pandas-cut-epyc24.svg)
  <figcaption><strong>Figure 41.</strong> Interval binning + GroupBy (500,000 rows, 10 bins: <code>cut</code> + <code>groupby</code> mean and count) on 24-core Colab EPYC. <code>parakeet.pandas</code> (3.06 ms) and direct <code>pd.DataFrame</code> (5.13 ms) run 3.4–5.8× faster than eager <code>pd.cut</code> + <code>groupby</code> (17.70 ms).</figcaption>
</figure>

<figure markdown="span">
  ![@par.record Portfolio class latency on 24-core EPYC](assets/bench-pandas-record-epyc24.svg)
  <figcaption><strong>Figure 42.</strong> Object-oriented <code>@par.record</code> <code>Portfolio</code> class (<code>__init__</code>, <code>@property</code>, methods, and attribute updates over 500,000 positions) on 24-core Colab EPYC. Compiled <code>@par.record</code> runs in 0.319 ms vs. 1.56 ms for the identical class running eagerly over NumPy arrays (4.9× faster).</figcaption>
</figure>

| Workload | Colab 24-core EPYC (`parakeet.pandas` / direct `pd` / eager `pandas`) | Apple M1 Pro 10-core (`parakeet.pandas` / direct `pd` / eager `pandas`) | Cold compile (`first_call_s`, EPYC / M1) |
|---|---:|---:|---:|
| Filter + GroupBy 4-Agg (`500k` rows, 64 groups) | **1.37** (NumPy) / 1.98 (dense) / 2.08 (`SeriesGB`) / 8.14 (dyn) / 10.28 (`pd.DF`) vs. 15.97 ms | **0.885** (NumPy) / 1.36 (dense) / 1.43 (`SeriesGB`) / 3.89 (dyn) / 6.24 (`pd.DF`) vs. 7.34 ms | `0.35–0.50 s` / `0.38–1.40 s` |
| Multi-Key GroupBy (`500k` rows, 512 groups) | 26.11 / 30.90 (`pd.DF`) vs. **24.54 ms** (`pandas`) | 11.46 / 14.39 (`pd.DF`) vs. **11.09 ms** (`pandas`) | `0.49 s` / `0.45 s` (`0.033` / `0.015 s` hit on `pd.DF`) |
| Left Join + Sort + Top-50 (`200k` rows, string col) | **9.68** / 11.08 (`pd.DF`) vs. 13.18 ms | **7.05** / 11.87 (`pd.DF`) vs. 10.69 ms | `0.71 s` / `0.55 s` (`0.58` / `0.48 s` on `pd.DF`) |
| `merge_asof` Backward Join (`200k × 200k`) | **2.39** / 4.46 (`pd.DF`) vs. 5.34 ms | **3.40** / 4.90 (`pd.DF`) vs. 3.93 ms | `0.22 s` / `0.42 s` (`0.005` / `0.006 s` hit on `pd.DF`) |
| Time-Series Rolling + EWM + Returns (`500k` rows) | **1.74** / 1.76 (`pd.Series`) vs. 42.72 ms | 2.02 / **1.95** (`pd.Series`) vs. 31.07 ms | `0.31 s` / `0.39 s` (`0.002` / `0.002 s` hit) |
| EWM(`span=19`) Mean/Std + Expanding (`500k` rows) | 4.03 / **4.03** (`pd.Series`) vs. 25.77 ms | 4.44 / **4.11** (`pd.Series`) vs. 21.61 ms | `0.30 s` / `0.38 s` (`0.004` / `0.004 s` hit) |
| String `.str` Pipeline (`200k` rows, 4 ops) | **1.15** / 1.33 (`pd Arrow`) vs. 16.98 (`pyarrow`) / 113.69 ms (`obj`) | **0.958** / 1.11 (`pd Arrow`) vs. 13.54 (`pyarrow`) / 84.59 ms (`obj`) | `0.27 s` / `0.40 s` (`0.002` / `0.001 s` hit) |
| Clean + Clip + Between + Rank (`200k`, 10% nulls) | 6.46 / **5.80** (`pd Float64`) vs. 26.23 ms | **3.46** / 3.59 (`pd Float64`) vs. 18.90 ms | `0.36 s` / `0.40 s` (`0.006` / `0.004 s` hit) |
| `cut` Binning + GroupBy (`500k` rows, 10 bins) | **3.06** / 5.13 (`pd.DF`) vs. 17.70 ms | **3.25** / 5.52 (`pd.DF`) vs. 15.79 ms | `0.26 s` / `0.35 s` (`0.006` / `0.006 s` hit) |
| `@par.record` Portfolio Class (`500k` positions) | **0.319 ms** (`@par.record`) vs. 1.56 ms (`Python + NumPy`) | **0.163 ms** (`@par.record`) vs. 1.60 ms (`Python + NumPy`) | `0.14 s` / `0.31 s` |
| Idiomatic GC-Content (`10M` DNA bases) | **0.721** (`Alphabet`) / 2.40 (set comp) / 2.56 (1T) vs. 6.01 ms (`NumPy`) | **1.60** (set comp) / 1.62 (`Alphabet`) / 2.45 (1T) vs. 6.45 ms (`NumPy`) | `0.09–0.12 s` / `0.30–0.31 s` |

On GroupBy, `merge_asof`, time series, string Arrow `Series`, cleaning/ranking,
and `cut`, passing a real `pandas.DataFrame` or `pandas.Series` reuses the
compiled binary from `parakeet.pandas` in `0.001–0.033 s` without recompiling.
On the left join, the pandas object string column imports via Arrow with
`int32` offsets while `RaggedArray.from_sequences` uses `int64` offsets,
triggering one separate specialization (`0.48–0.58 s`).

### How coding style affects speed (24-core Colab EPYC &amp; Apple M1 Pro)

The tables below compare all coding styles in
[`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py)
with cold caches (`n = 11` replicates):

* **`_numpy`:** standard NumPy array expressions and broadcasting.
* **`_comp`:** plain Python list comprehensions (`[f(x) for x in xs]`).
* **`_par` / `parakeet.scipy`:** explicit `par.map` / `par.parfor` / `par.allpairs` or `parakeet.scipy.signal.lfilter`.
* **Plain `for` loop:** compiled to 1T native C, or auto-parallelized as an affine prefix scan on EMA (`ema_scan`).

#### 24-core Colab AMD EPYC 7B13 (with Numba parallel &amp; 1T)

| Workload (24-core Colab EPYC) | Comprehension (`_comp`) | NumPy (`_numpy`) | `par.*` / `parakeet.scipy` | Plain `for` loop | Fastest comparator / baselines |
|---|---:|---:|---:|---:|---:|
| Black-Scholes (`2M` float64) | 7.96 ms | 8.20 ms | 6.90 ms (`par.map`) | 105.7 ms (1T) | **Numba parallel 4.02 ms**; Numba 1T `84.2`; NumPy `124.8`; PyTorch `251.7 ms` |
| Mandelbrot (`1,024²`, 100 iters) | 5.00 ms | - | **4.81 ms** (`par.allpairs`) | 84.98 ms (1T) | Numba parallel `7.83 ms`; Numba 1T `80.1`; NumPy `849.3 ms` |
| Direct N-Body (`4,096` bodies) | 6.84 ms | 9.81 ms | **4.74 ms** (`par.parfor`) | 53.86 ms (1T) | Numba parallel `4.84 ms`; PyTorch `124.2`; NumPy `913.9 ms` |
| 2D Jacobi (`1,024²`, 20 steps) | 9.50 ms | 8.14 ms | 5.41 ms (`par.parfor`) | 14.62 ms (1T) | **Numba parallel 1.74 ms**; NumPy `23.4`; PyTorch `26.3 ms` |
| EMA Scan (`10M` float32) | - | - | **2.36 ms** (`parakeet.scipy.signal.lfilter`) | 4.20 ms (auto-parallel scan) / 25.1 ms (1T) | Numba 1T `18.79 ms`; SciPy `lfilter` `56.40 ms` |
| K-Means Lloyd (`200K × 32`, `K=64`) | 12.73 ms | **11.48 ms** | - | 291.2 ms (1T) | Numba parallel `16.11 ms`; sklearn `45.96`; PyTorch `101.0`; NumPy `145.7 ms` |

#### Apple M1 Pro (10 cores, no Numba installed)

| Workload (Apple M1 Pro, 10 cores) | Comprehension (`_comp`) | NumPy (`_numpy`) | `par.*` / `parakeet.scipy` | Plain `for` loop | Reference baselines |
|---|---:|---:|---:|---:|---:|
| Black-Scholes (`2M` float64) | **5.61 ms** | 6.27 ms | **5.61 ms** (`par.map`) | 39.96 ms (1T) | PyTorch `18.91 ms`; NumPy `55.78 ms` |
| Mandelbrot (`1,024²`, 100 iters) | **10.42 ms** | - | 11.38 ms (`par.allpairs`) | 73.25 ms (1T) | NumPy `389.3 ms` |
| Direct N-Body (`4,096` bodies) | 9.28 ms | 10.11 ms | **4.34 ms** (`par.parfor`) | 24.10 ms (1T) | PyTorch `33.64 ms`; NumPy `462.5 ms` |
| 2D Jacobi (`1,024²`, 20 steps) | 6.68 ms | 5.15 ms | **2.18 ms** (`par.parfor`) | 4.80 ms (1T) | NumPy `16.47 ms`; PyTorch `38.11 ms` |
| EMA Scan (`10M` float32) | - | - | **3.65 ms** (`parakeet.scipy.signal.lfilter`) | 3.75 ms (auto-parallel scan) / 20.26 ms (1T) | SciPy `lfilter` `38.99 ms` |
| K-Means Lloyd (`200K × 32`, `K=64`) | 20.70 ms | 20.71 ms | - | 135.1 ms (1T) | **PyTorch 15.48 ms**; sklearn `30.19 ms`; NumPy `59.49 ms` |

Across Black-Scholes, N-body, and K-means, plain Python list comprehensions
match or beat NumPy-style broadcasting inside `@par.jit`. On 2D Jacobi, the
comprehension allocates a fresh interior grid per step, while `par.parfor` and
the 1T loop update double-buffered grids in place. On K-means, PyTorch `cdist`
leads on M1 Pro (`15.48 ms` vs. `20.70 ms`), while Parakeet leads on 24-core
Colab EPYC (`11.48 ms` vs. Numba `16.11 ms` and PyTorch `101.0 ms`).

---

## Diverse algorithms (24-core EPYC and NVIDIA A100) {#diverse-algorithms-24-core-epyc-and-nvidia-a100}

To test Parakeet across algorithms outside our core pairwise, tree, tabular,
and bioinformatics benchmarks, [`examples/diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py)
and [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py)
implement seven classic examples inspired by the Numba, scikit-learn, SciPy,
scikit-image, PyTorch, and JAX documentation. Each workload is written in
15–35 lines of idiomatic Python and benchmarked head-to-head against both
dedicated domain libraries (`scipy.sparse`, `scikit-image`, `scipy.special`,
`scikit-learn`) and ML/JIT frameworks (`Numba`, `PyTorch`, `JAX`, `NumPy`).

### 24-core Colab AMD EPYC (all 7 algorithms, `JAX_PLATFORMS=cpu`)

Across the seven workloads on 24-core EPYC, **Numba leads 3/7** (PageRank,
1-pass logistic regression, Lorenz RK4), **JAX leads 2/7** (2D bilateral
filter, Sinkhorn OT), and **Parakeet leads 2/7** (batched DTW and HMM Viterbi).
Parakeet runs faster than every dedicated domain library (`5.5×` faster than
`scipy.sparse` CSR on PageRank, `18.8×` faster than `scikit-image` on the
bilateral filter, and `22.2×` faster than SciPy on Sinkhorn), beats PyTorch on
6 of 7 workloads, and compiles `3.2–7.1×` faster than Numba.

<figure markdown="span">
  ![Sparse graph PageRank on 24-core EPYC](assets/bench-diverse-pagerank-epyc24.svg)
  <figcaption><strong>Figure 43.</strong> Sparse graph PageRank (100,000 nodes, 2,000,000 edges, 25 CSR SpMV iterations, 24-core Colab EPYC). Parallel Numba leads (9.61 ms, cold 1.50 s); Parakeet's 1-line comprehension runs in 12.04 ms (cold 0.21 s, 7.1× faster compile), ahead of <code>par.parfor</code> (16.47 ms), PyTorch sparse CSR (20.23 ms), SciPy CSR (65.72 ms), and JAX <code>segment_sum</code> (123.2 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2D bilateral image filter on 24-core EPYC](assets/bench-diverse-bilateral-epyc24.svg)
  <figcaption><strong>Figure 44.</strong> 2D edge-preserving bilateral image filter (512 × 512 float32, 7 × 7 window, 24-core Colab EPYC). JAX <code>jit</code> leads (1.14 ms) by vectorizing 49 shifted slices with XLA SIMD <code>exp</code>; parallel Numba runs in 5.29 ms, and Parakeet's flat 2D comprehension runs in 5.88 ms (cold 0.17 s), 5.6× faster than PyTorch <code>unfold</code> (32.74 ms) and 18.8× faster than <code>scikit-image</code> (110.4 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Sinkhorn optimal transport on 24-core EPYC](assets/bench-diverse-sinkhorn-epyc24.svg)
  <figcaption><strong>Figure 45.</strong> Log-stabilized Sinkhorn optimal transport (2,048 × 2,048 points in D=16, 20 iterations, 24-core Colab EPYC). JAX leads (71.96 ms), followed closely by PyTorch (76.92 ms) and Parakeet precomputed-cost NumPy (79.97 ms), all 22–25× faster than SciPy <code>cdist + logsumexp</code> (1,774 ms). Streaming O(N)-memory variants run in 174.8 ms (Numba) and 210.6 ms (Parakeet <code>parfor</code>).</figcaption>
</figure>

<figure markdown="span">
  ![L2-regularized logistic regression on 24-core EPYC](assets/bench-diverse-logreg-epyc24.svg)
  <figcaption><strong>Figure 46.</strong> L2-regularized logistic regression (100,000 × 64, 50 full-batch GD steps, 24-core Colab EPYC). Single-pass chunked Numba leads (22.24 ms, cold 1.18 s) ahead of Parakeet's 1-pass <code>parfor</code> (27.81 ms, cold 0.25 s). Among automatic-differentiation implementations, JAX <code>value_and_grad</code> (95.95 ms) leads ahead of Parakeet <code>par.value_and_grad</code> (319.9 ms) and PyTorch autograd (483.4 ms). <code>scikit-learn</code> L-BFGS (126.3 ms) is plotted as a reference quasi-Newton solver on the same objective.</figcaption>
</figure>

<figure markdown="span">
  ![Batched dynamic time warping on 24-core EPYC](assets/bench-diverse-dtw-epyc24.svg)
  <figcaption><strong>Figure 47.</strong> Batched exact Dynamic Time Warping (1,000 pairs of length 128, 24-core Colab EPYC). Parakeet <code>par.parfor</code> leads (2.63 ms, cold 0.21 s), running 2.3× faster than parallel Numba (6.00 ms), 35× faster than JAX <code>vmap + lax.scan</code> (92.70 ms), 54× faster than PyTorch anti-diagonal batching (141.4 ms), and 368× faster than NumPy (968.2 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched HMM Viterbi decoding on 24-core EPYC](assets/bench-diverse-viterbi-epyc24.svg)
  <figcaption><strong>Figure 48.</strong> Batched log-space HMM Viterbi decoding (2,000 sequences × 128 steps × 16 states, forward max-product + traceback, 24-core Colab EPYC). Parakeet <code>par.parfor</code> leads (5.06 ms, cold 0.19 s), running 2.4× faster than parallel Numba (11.98 ms), 5.0× faster than JAX <code>lax.scan</code> (25.03 ms), 8.6× faster than PyTorch (43.30 ms), and 69× faster than NumPy (348.3 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched RK4 Lorenz ODE ensemble on 24-core EPYC](assets/bench-diverse-lorenz-epyc24.svg)
  <figcaption><strong>Figure 49.</strong> Batched 4th-order Runge-Kutta Lorenz chaotic ODE ensemble (100,000 trajectories × 500 steps, 24-core Colab EPYC). Parallel Numba leads (45.11 ms, cold 0.58 s), followed by Parakeet <code>par.parfor</code> (52.89 ms, cold 0.18 s), running 4.5× faster than JAX <code>fori_loop</code> (236.6 ms), 8.7× faster than PyTorch (460.9 ms), and 20.2× faster than NumPy (1,069 ms).</figcaption>
</figure>

| Workload (24-core Colab EPYC) | Parakeet (fastest) | Parakeet (other styles) | Fastest comparator / baselines | Cold compile (Parakeet) |
|---|---:|---:|---:|---:|
| Sparse PageRank (`100k` nodes, `2M` edges) | 12.04 ms (`comp`) | 16.47 ms (`parfor`) / 149.5 ms (1T) | **Numba par 9.61 ms**; PyTorch CSR `20.23`; SciPy CSR `65.72`; JAX `123.2 ms` | `0.21–0.30 s` |
| 2D Bilateral filter (`512 × 512`, `7×7`) | 5.88 ms (`2D comp`) | 6.27 ms (`parfor`) | **JAX 1.14 ms**; Numba `5.29`; PyTorch `32.74`; `scikit-image` `110.4 ms` | `0.17–1.62 s` |
| Sinkhorn OT (`2,048 × 2,048`, `D=16`) | 79.97 ms (`NumPy C`) | 210.6 ms (`online parfor`) | **JAX 71.96 ms**; PyTorch `76.92`; Numba online `174.8`; SciPy `1,774 ms` | `0.38–0.45 s` |
| L2 Logistic Regression (`100k × 64`, 50 steps) | 27.81 ms (`1-pass parfor`) | 249.1 ms (`manual`) / 319.9 ms (`value_and_grad`) | **Numba 1-pass 22.24 ms**; JAX AD `95.95`; sklearn L-BFGS `126.3`; NumPy `217.9`; PyTorch AD `483.4 ms` | `0.25–0.73 s` |
| Batched DTW (`1,000 × 128`) | **2.63 ms** (`parfor`) | 26.83 ms (1T) | Numba `6.00`; JAX `92.70`; PyTorch `141.4`; NumPy `968.2 ms` | `0.16–0.21 s` |
| Batched HMM Viterbi (`2,000 × 128 × 16`) | **5.06 ms** (`parfor`) | - | Numba `11.98`; JAX `25.03`; PyTorch `43.30`; NumPy `348.3 ms` | `0.19 s` |
| RK4 Lorenz ODE (`100k × 500` steps) | 52.89 ms (`parfor`) | 890.4 ms (`NumPy`) | **Numba par 45.11 ms**; JAX `236.6`; PyTorch `460.9`; NumPy `1,069 ms` | `0.18–2.16 s` |

### NVIDIA A100 GPU subset (4 GPU-parallel workloads)

On NVIDIA A100-SXM4-40GB, the exact same Python functions run GPU-resident via
`par.options(backend="cuda")` and `par.to_device(..., backend="cuda")` with
zero CPU fallbacks. **Parakeet leads on the RK4 Lorenz ODE ensemble**
(`1.806 ms`, `3.0×` faster than JAX and `194×` faster than PyTorch eager)
because every CUDA thread keeps its `(x, y, z)` trajectory in scalar registers
for all 500 steps. On the 2D bilateral filter, Parakeet's flat 2D comprehension
runs in `0.567 ms` (within ~8% of `torch.compile`'s `0.525 ms` while compiling
`12.4×` faster). **JAX leads 3/4 on A100** (bilateral `0.333 ms`, Sinkhorn
`5.320 ms`, and cuBLAS-backed logistic regression `8.938 ms`).

<figure markdown="span">
  ![2D bilateral image filter on NVIDIA A100](assets/bench-diverse-bilateral-a100.svg)
  <figcaption><strong>Figure 50.</strong> 2D bilateral image filter on NVIDIA A100 (1,024 × 1,024 float32, 7 × 7 window). JAX <code>jit</code> leads (0.333 ms, cold 1.47 s), followed by <code>torch.compile</code> (0.525 ms, cold 9.51 s) and Parakeet's flat 2D comprehension compiled to a single CUDA kernel (0.567 ms, cold 0.76 s), 4.6× faster than PyTorch eager (2.61 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Sinkhorn optimal transport on NVIDIA A100](assets/bench-diverse-sinkhorn-a100.svg)
  <figcaption><strong>Figure 51.</strong> Log-stabilized Sinkhorn optimal transport on NVIDIA A100 (4,096 × 4,096, D=16, 20 iterations). JAX <code>jit</code> (5.32 ms, cold 73.6 s) and <code>torch.compile</code> (5.64 ms, cold 8.27 s) lead, ahead of PyTorch eager (18.86 ms), Parakeet precomputed-cost CUDA (47.55 ms, cold 1.68 s), and Parakeet streaming O(N)-memory CUDA (393.5 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched RK4 Lorenz ODE ensemble on NVIDIA A100](assets/bench-diverse-lorenz-a100.svg)
  <figcaption><strong>Figure 52.</strong> Batched RK4 Lorenz chaotic ODE ensemble on NVIDIA A100 (250,000 trajectories × 500 steps). Parakeet <code>par.parfor</code> leads (1.806 ms, cold 0.26 s), running 3.0× faster than JAX <code>fori_loop</code> (5.410 ms, cold 0.18 s) and 194× faster than PyTorch eager (350.2 ms) by holding all 500 RK4 steps in per-thread scalar registers.</figcaption>
</figure>

<figure markdown="span">
  ![L2-regularized logistic regression on NVIDIA A100](assets/bench-diverse-logreg-a100.svg)
  <figcaption><strong>Figure 53.</strong> L2-regularized logistic regression on NVIDIA A100 (200,000 × 64 float64, 50 full-batch GD steps). JAX <code>jit + value_and_grad</code> leads (8.94 ms), followed by PyTorch autograd (33.95 ms, cuBLAS) and Parakeet CUDA (50.99 ms manual GEMV, 52.40 ms <code>par.value_and_grad</code>, zero cuBLAS).</figcaption>
</figure>

| Workload (NVIDIA A100-SXM4-40GB) | Parakeet (CUDA) | PyTorch (CUDA eager / `compile`) | JAX (`CUDA jit`) | Cold compile (Parakeet vs. JAX / `compile`) |
|---|---:|---:|---:|---|
| 2D Bilateral (`1,024 × 1,024`, `7×7`) | 0.567 ms (`2D comp`) | 2.61 ms / 0.525 ms | **0.333 ms** | `0.76 s` vs. `1.47 s` (JAX) / `9.51 s` (`compile`) |
| Sinkhorn OT (`4,096 × 4,096`, 20 iters) | 47.55 ms (`C`) / 393.5 ms (`O(N)`) | 18.86 ms / 5.64 ms | **5.32 ms** | `1.68 s` vs. `73.59 s` (JAX) / `8.27 s` (`compile`) |
| RK4 Lorenz ODE (`250k × 500` steps) | **1.806 ms** (`parfor`) | 350.2 ms (eager) | 5.41 ms | `0.26 s` vs. `0.18 s` (JAX) |
| L2 Logistic Regression (`200k × 64`, 50 steps) | 50.99 ms (`GEMV`) / 52.40 ms (`AD`) | 33.95 ms (autograd) | **8.94 ms** | `0.54–0.77 s` vs. `0.40 s` (JAX) |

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
  ![Compile time vs. warmed runtime on 24-core EPYC diverse suite](assets/bench-pareto-diverse-epyc24.svg)
  <figcaption><strong>Figure 54.</strong> Cold compile time (s) vs. warmed runtime (ms) on 24-core Colab EPYC across the 7 diverse algorithms (log-log; bottom-left is faster compile and faster run). Dashed lines link Parakeet, Numba, and JAX CPU on the same benchmark: Parakeet compiles in 0.17–0.45 s (3.2–7.1× faster than Numba) while leading DTW and Viterbi and trailing Numba narrowly on PageRank, LogReg, and Lorenz RK4.</figcaption>
</figure>

<figure markdown="span">
  ![Compile time vs. warmed runtime on 32-core CPU scientific, bio, and array suites](assets/bench-pareto-cpu32-scibio.svg)
  <figcaption><strong>Figure 55.</strong> Cold compile time (s) vs. warmed runtime (ms) on 32-core CPU across 13 scientific, bioinformatics, and array benchmarks (Parakeet vs. Numba and PyKeOps, fresh cache). Parakeet clusters on the left (0.23–0.69 s compile, 1.6–11.4× faster than Numba and 9–19× faster than PyKeOps) while Numba achieves lower warmed latency on several loop-heavy bio and array kernels.</figcaption>
</figure>

<figure markdown="span">
  ![Compile time vs. warmed runtime on NVIDIA A100 GPU](assets/bench-pareto-a100-gpu.svg)
  <figcaption><strong>Figure 56.</strong> Cold compile time (s) vs. warmed runtime (ms) on NVIDIA A100 GPU across diverse GPU kernels and TF32 nanoGPT training (Parakeet CUDA vs. <code>torch.compile</code> and JAX <code>jit</code>). On Lorenz RK4, Parakeet leads warmed runtime (1.81 ms) at 0.26 s compile; on Bilateral, Parakeet matches <code>torch.compile</code> within ~8% (0.57 vs. 0.53 ms) at 12.4× faster compile (0.76 vs. 9.51 s); on Sinkhorn and nanoGPT, JAX spends 21–74 s autotuning to reach faster warmed execution.</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on NVIDIA A100 for small nanoGPT](assets/bench-compile-nanogpt-small-a100.svg)
  <figcaption><strong>Figure 57.</strong> Cold first-call compile time on NVIDIA A100 for small nanoGPT (16 × 64 × 128 × 2L; forward + backward + Adam). Parakeet TF32 compiles in 8.4 s (vs. 5.4 s for <code>torch.compile</code> TF32, 20.7 s for JAX TF32, and 63.4 s for JAX FP32).</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on NVIDIA A100 for medium nanoGPT](assets/bench-compile-nanogpt-med-a100.svg)
  <figcaption><strong>Figure 58.</strong> Cold first-call compile time on NVIDIA A100 for medium nanoGPT (32 × 128 × 256 × 4L). Parakeet functional TF32 compiles in 19.8 s (vs. 14.0–18.7 s for <code>torch.compile</code>, 31.4 s for JAX TF32, and 79.9 s for JAX FP32).</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time and shape reuse on 32-core CPU array kernels](assets/bench-compile-cpu32-array.svg)
  <figcaption><strong>Figure 59.</strong> Cold first-call compile time and shape reuse on 32-core CPU array kernels. Parakeet compiles once per <code>(rank, dtype)</code> (0.25–0.54 s) and hits cache in 2–5 ms when resizing from <code>256×1024×3</code> to <code>1024×4096×32</code>, whereas PyKeOps recompiles C++ for each feature dimension (4.75–5.69 s). <em>Note:</em> Numba is also shape-polymorphic; its 0.55–0.96 s second-shape times in this JSON reflect a fresh <code>@njit</code> adapter closure per benchmark call rather than shape-triggered recompilation.</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on 32-core CPU scientific suite](assets/bench-compile-cpu32-scientific.svg)
  <figcaption><strong>Figure 60.</strong> Cold first-call compile time on the 32-core CPU scientific suite (fresh cache per stage). Parakeet's fastest style compiles in 0.23–0.59 s across all six workloads, 1.6–6.0× faster than Numba (0.45–3.54 s).</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time on 32-core CPU bioinformatics suite](assets/bench-compile-cpu32-bio.svg)
  <figcaption><strong>Figure 61.</strong> Cold first-call compile time on the 32-core CPU bioinformatics suite (fresh cache per stage). Parakeet compiles 2.3–11.4× faster than parallel Numba on Myers edit distance (0.66 vs. 3.80 s), Gotoh (0.69 vs. 1.79 s), Tanimoto (0.51 vs. 1.14 s), and BAM pileup (0.40 vs. 4.55 s; Numba 1T: 0.41 s). On Kabsch 3D SVD (no Numba arm), Parakeet compiles its unrolled 3×3 SVD in 4.62 s.</figcaption>
</figure>

| Suite &amp; Workload | Parakeet cold compile | Comparator cold compile | Warmed speedup / tradeoff |
|---|---:|---:|---|
| A100 nanoGPT Small (`L=2`, TF32 / FP32) | 8.4 s / **13.3 s** | `torch.compile` **5.4 s** / 15.2 s; JAX `20.7 s` / `63.4 s` | JAX `2.7–2.9×` faster warmed step, `2.5–4.8×` slower compile |
| A100 nanoGPT Medium (`L=4`, TF32 / FP32) | 19.8 s / 24.7 s | `torch.compile` **15.4 s** / **18.7 s**; JAX `31.4 s` / `79.9 s` | JAX `2.2–2.3×` faster warmed step, `1.6–3.2×` slower compile |
| 32-core CPU 1-NN (`256×3 → 1024×32`) | **0.54 s → 0.002 s** (hit) | PyKeOps `4.75 s → 5.59 s`; Numba `1.00 s` (fresh closure `0.55 s`) | Shape-polymorphic reuse vs. PyKeOps; faster warmed than both |
| 32-core CPU RBF (`256×3 → 1024×32`) | **0.25 s → 0.005 s** (hit) | PyKeOps `4.76 s → 5.69 s`; Numba `1.48 s` (fresh closure `0.96 s`) | Shape-polymorphic reuse vs. PyKeOps; Parakeet leads warmed (`2.93 ms`) |
| 32-core CPU Scientific (6 kernels) | **0.23–0.59 s** | Numba `0.45–3.54 s` | `1.6–6.0×` faster compile; Numba leads 4/6 warmed on 32 cores |
| 32-core CPU Bio (4 Numba-compared kernels) | **0.40–0.69 s** | Numba parallel `1.14–4.55 s` (1T pileup `0.41 s`) | `2.3–11.4×` faster compile; Numba faster warmed on Myers/Gotoh/Tanimoto/pileup |
| 32-core CPU Kabsch 3D SVD (`2,000 × 128`) | 4.62 s (`comp`) / 5.48 s (`map`) | **NumPy / Biotite / PyTorch 0.04–0.05 s** (precompiled LAPACK) | Compiles full 3×3 SVD; `6.6–25×` faster once warmed |

---

## Hardware, methodology, and raw data

### Environments

* **NVIDIA A100 GPU:** NVIDIA A100-SXM4-40GB on Google Colab, GPU-resident
  `float32` inputs (TF32 Tensor Cores enabled where noted; `float64` on A100
  diverse Lorenz/LogReg), explicit CUDA synchronization before and after every
  replicate, `n = 21` kernel replicates, `n = 20` training steps, and `n = 7`
  replicates on the diverse suite.
* **32-core CPU:** 32-core x86_64 Linux worker (Modal, `cpu=(32, 32)`, `32 GiB`
  container memory, Python 3.12, NumPy 2.5), `32` threads, `n = 11` replicates
  for the array, scientific, and bioinformatics suites (`n = 3–5` for slow
  baselines) and `n = 9` replicates for GBDT tree training.
* **24-core Colab AMD EPYC 7B13:** Google Colab TPU v5e1 host (24 cores, 47 GiB
  RAM, Python 3.13, pandas 2.2.3, Numba, PyTorch, SciPy, scikit-learn,
  scikit-image, JAX with `JAX_PLATFORMS=cpu`), `24` threads, cold
  `PARAKEET_CACHE_DIR` per suite, `n = 11` replicates (`n = 7` on the diverse
  suite; `n = 3–5` for slow baselines and 1T loops).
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
  similarly `cut_groupby_500k` passes known `n_groups=10` for the 10-bin `cut`
  output while pandas runs dynamic `groupby(b)`; `df[df["active"]]` filters all
  three columns while the NumPy + scatter arm filters only `dept` and `salary`).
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
* On RNA-seq transcript quantification (`rnaseq_quant_100k`), `salmon quant`
  (`v1.10.0`) is timed as an end-to-end CLI process that parses FASTQ records
  from disk, runs default selective alignment and equivalence-class
  quantification, and writes `quant.sf` to disk, whereas Parakeet's
  `rnaseq_quant_kmer_em_rolling` runs purely in memory over preloaded read
  arrays with a lightweight canonical k-mer index and 50 EM iterations (both
  verified at Pearson `r > 0.98–0.99` against ground-truth isoform counts).
* On Kabsch 3D RMSD, Biotite converts coordinates to `float32`, while Parakeet,
  PyTorch, and NumPy compute in `float64`.
* On `edlib`, `rapidfuzz`, `parasail`, and `RDKit`, part of Parakeet's speedup
  comes from batching all queries inside one GIL-free compiled loop instead of
  crossing the Python-to-C boundary once per read or compound.
* On the diverse algorithm suite (`benchmarks/diverse_suite.py`), the 24-core
  Colab EPYC CPU run sets `JAX_PLATFORMS=cpu` so JAX executes strictly on CPU
  (zero TPU compilations). On logistic regression (`logreg_100k`), all GD arms
  run the exact same 50 full-batch steps verified to `max_abs < 1e-6`, whereas
  `scikit-learn (L-BFGS solver)` runs SciPy's quasi-Newton L-BFGS solver to
  convergence on the equivalent L2 objective (`C = 1 / (N * lam)`). On the
  bilateral filter, `scikit-image` uses a 10,000-bin intensity LUT approximation
  (`bins=10000`) while Parakeet, Numba, PyTorch, and JAX evaluate exact `exp()`.
* On CPU, Parakeet's pairwise fold uses an `8 KiB` (`16 × 128` float32) score
  tile per active strip; on GPU, it uses a `16 KiB` shared-memory tile per block
  and `O(Q · #tiles)` partial winners rather than an `O(Q · R)` distance matrix.

### Raw JSON downloads

* **NVIDIA A100:**
  [large-scale](assets/colab-a100-large.json) ·
  [release-scale](assets/colab-a100-release.json) ·
  [nanoGPT suite](assets/colab-a100-nanogpt.json) ·
  [PTX vs. NVRTC vs. nvcc](assets/colab-a100-nanogpt-compilers.json) ·
  [pairwise scaling](assets/colab-a100-pairwise.json) ·
  [diverse algorithms](assets/colab-a100-diverse.json)
* **32-core CPU:**
  [array suite](assets/modal-cpu32-release.json) ·
  [GBDT trees](assets/modal-cpu32-trees.json) ·
  [scientific suite](assets/modal-cpu32-scientific.json) ·
  [bioinformatics suite](assets/modal-cpu32-bio.json)
* **24-core Colab AMD EPYC 7B13:**
  [tabular / pandas suite](assets/colab-epyc24-pandas.json) ·
  [scientific idiomatic styles](assets/colab-epyc24-scientific.json) ·
  [array suite](assets/colab-epyc24-release.json) ·
  [bioinformatics suite](assets/colab-epyc24-bio.json) ·
  [diverse algorithms](assets/colab-epyc24-diverse.json)
* **Apple M1 Pro (10-core CPU):**
  [tabular / pandas suite](assets/pandas-suite-m1pro.json) ·
  [scientific idiomatic styles](assets/scientific-idioms-m1pro.json) ·
  [bioinformatics suite](assets/bio-benchmarks-m1pro.json)
* **Earlier baselines:**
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
| Diverse algorithms suite (CPU &amp; A100 GPU) | [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py) | `python -m benchmarks.diverse_suite --repeats 7 --json out.json` (add `--gpu` on CUDA) |
| GBDT decision-tree benchmark | [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/tree_models.py) | `python -m benchmarks.tree_models --threads 32 --json out.json` |
| GPU exact 1-NN pairwise fold scaling | [`benchmarks/gpu_pairwise_fold.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/gpu_pairwise_fold.py) | `python -m benchmarks.gpu_pairwise_fold` |
| Colab GPU &amp; CPU benchmark runner | [`tools/colab_full_bench.py`](https://github.com/iskandr/parakeet/blob/master/tools/colab_full_bench.py) | `PK_BENCH_MODE=cpu PK_COLAB_TPU=v5e1 runplz colab tools/colab_full_bench.py` |
| Modal 32-core CPU runner | [`tools/modal_cpu32_bench.py`](https://github.com/iskandr/parakeet/blob/master/tools/modal_cpu32_bench.py) | `modal run tools/modal_cpu32_bench.py` |
| Regenerate all single-panel SVG figures | [`tools/gen_benchmark_figures.py`](https://github.com/iskandr/parakeet/blob/master/tools/gen_benchmark_figures.py) | `python tools/gen_benchmark_figures.py` |

For earlier hardware baselines (24-core EPYC array/bio, NVIDIA L4, and Apple
M1 Pro bio), see [Earlier hardware baselines](benchmarks-archive.md).
