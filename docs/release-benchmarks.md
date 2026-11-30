# Benchmarks

<a id="overview"></a>

Parakeet compiles idiomatic Python and NumPy into native multi-core CPU and GPU
code via online monoid tiling, rematerialized reverse-mode AD, cache and shared-memory
tiling, and algebraic fusion. Below are head-to-head measurements against general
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

Cross-tier workloads run at identical problem shapes on NVIDIA A100 GPU and
32-core CPU via [`python -m benchmarks`](https://github.com/iskandr/parakeet/blob/master/benchmarks/__main__.py)
(runnable on [Modal](https://github.com/iskandr/parakeet/blob/master/tools/modal_suite_bench.py)
or [Google Colab via `runplz`](https://github.com/iskandr/parakeet/blob/master/tools/colab_full_bench.py)),
with GPU runs in the upper band and CPU runs in the lower band on a shared
logarithmic latency axis separated by a dashed divider. Earlier single-tier
baselines are archived on [Earlier hardware baselines](benchmarks-archive.md).

---

## 1. Exact 1-NN search {#exact-1-nn-search}

<a id="gpu-workloads-nvidia-a100"></a>

*Source:* Parakeet [`nearest_numpy` / `comp` / `par` / `exact_1nn`](https://github.com/iskandr/parakeet/blob/master/examples/algebraic_gallery.py#L44) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py#L534)

Computing exact Euclidean 1-nearest neighbors over `24,576 × 98,304 × 32`
(`2.42 billion` pairs, `float32`) would materialize a `309 GB` intermediate
broadcast tensor (causing both CuPy on A100 and NumPy on CPU to OOM). Parakeet's
online monoid tiling folds the pairwise argmin in shared memory / L1 cache with
zero `Q × R` allocation and exact first-index tie/NaN semantics.

* **NVIDIA A100 (TF32):** Faiss `IndexFlatL2` leads (**17.52 ms**), followed
  by `torch.compile (cdist)` (`18.66 ms`). All four Parakeet coding styles
  cluster at `30.59–32.85 ms`, ahead of PyKeOps (`42.66 ms`), PyTorch `cdist`
  (`47.13 ms`), `torch.compile` broadcast (`75.07 ms`), and JAX `jit`
  (`130.12 ms`).
* **32-core CPU (matched shape):** **Parakeet `par.*` leads at 372.4 ms**
  (`422–435 ms` across NumPy, `par.map`, and comprehension), running `3.2×`
  faster than PyKeOps (`1,203 ms`), `4.3×` faster than Numba parallel
  (`1,600 ms`), `5.6×` faster than Faiss CPU (`2,087 ms`), `7.2×` faster than
  SciPy `cKDTree` (`2,670 ms`), and `27×` faster than scikit-learn brute
  (`10,070 ms`).

<figure markdown="span">
  ![Exact 1-NN search latency: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-1nn-gpu-cpu.svg)
  <figcaption><strong>Figure 1.</strong> Exact 1-NN search (24,576 × 98,304 × 32, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom), separated by a dashed divider on a shared log axis. CuPy and NumPy OOM (309 GB).</figcaption>
</figure>

| Implementation (`24,576 × 98,304 × 32`, float32) | A100 GPU (TF32) | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| Faiss (`IndexFlatL2`) | **17.52 ms** | 2,086.6 ms | `0.11 s` / `2.29 s` |
| `torch.compile` (`cdist` / broadcast) | 18.66 / 75.07 ms | - | `6.36 s` / - |
| Parakeet (best style: comp GPU / `par.*` CPU) | 30.59 ms (`30.59–32.85`) | **372.38 ms** (`372–435`) | `0.27–0.74 s` / `0.77–1.09 s` |
| PyKeOps (`Genred`) | 42.66 ms | 1,203.2 ms | `0.22 s` / `7.55 s` |
| PyTorch (`cdist`) | 47.13 ms | skipped (`>4 GB` guard) | `0.26 s` / - |
| JAX (`jit`) | 130.12 ms | - | `0.39 s` / - |
| Numba (`@njit(parallel=True)`) | - | 1,599.7 ms | - / `2.85 s` |
| SciPy (`cKDTree`) / scikit-learn (brute) | - | 2,670.2 / 10,070.3 ms | - / `2.85–10.08 s` |
| CuPy / NumPy (broadcast) | OOM (`309 GB`) | OOM (`309 GB`) | - |

### Scaling exact 1-NN with reference count {#scaling-exact-1-nn-with-reference-count}

Eliminating the materialized `Q × R` distance matrix changes both memory
scaling and GPU throughput. Both broadcasting NumPy and nested
[`par.map`](operators.md#map) compile to the same tiled pairwise fold with zero
host transfers.

<figure markdown="span">
  ![GPU exact 1-NN pairwise fold scaling on NVIDIA A100](assets/bench-scaling-1nn-a100.svg)
  <figcaption><strong>Figure 2.</strong> Exact 1-NN GPU latency scaling from 1,024 to 16,384 references (Q = 1,024, D = 32) on NVIDIA A100: Parakeet's tiled pairwise fold vs. its untiled materialized baseline (206× speedup at R = 16,384).</figcaption>
</figure>

<figure markdown="span">
  ![GPU exact 1-NN global scratch memory scaling from 1,024 to 16,384 references](assets/bench-scaling-1nn-memory.svg)
  <figcaption><strong>Figure 3.</strong> Exact 1-NN global device scratch memory scaling from 1,024 to 16,384 references: 21× reduction (64 MiB down to 3.0 MiB + 16 KiB shared memory per block).</figcaption>
</figure>

---

## 2. Gaussian / RBF kernel regression {#gaussian-rbf-kernel-regression}

*Source:* Parakeet [`rbf_regression_numpy` / `helpers` / `comp` / `par`](https://github.com/iskandr/parakeet/blob/master/examples/algebraic_gallery.py#L201) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py#L534)

Online softmax-weighted Nadaraya-Watson kernel regression over `24,576 × 98,304 × 32`
with 4 output channels (`float32`). Materializing the broadcast tensor requires
`309 GB` (CuPy and NumPy OOM).

* **NVIDIA A100 (TF32):** `torch.compile (cdist)` leads (**40.16 ms**),
  followed by PyKeOps (`46.45 ms`). All three GPU-valid Parakeet styles tie at
  `68.26–68.33 ms`, running faster than `torch.compile` broadcast (`96.98 ms`),
  PyTorch `cdist` (`104.03 ms`), and JAX `jit` (`155.61 ms`).
* **32-core CPU (matched shape):** **Parakeet comprehension leads at 1,379.8 ms**
  (`1,897–1,942 ms` for helpers/NumPy/`par.*`), ahead of Numba parallel
  (`2,328 ms`) and PyKeOps (`2,406 ms`).

<figure markdown="span">
  ![Gaussian RBF kernel regression: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-rbf-gpu-cpu.svg)
  <figcaption><strong>Figure 4.</strong> Gaussian / RBF kernel regression (24,576 × 98,304 × 32, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). CuPy and NumPy OOM (309 GB).</figcaption>
</figure>

| Implementation (`24,576 × 98,304 × 32`, float32) | A100 GPU (TF32) | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| `torch.compile` (`cdist` / broadcast) | **40.16 ms** / 96.98 ms | - | `4.40 s` / - |
| PyKeOps (`Genred`) | 46.45 ms | 2,406.3 ms | `0.15 s` / `8.42 s` |
| Parakeet (helpers / NumPy / `par.*`; comp on CPU) | 68.26–68.33 ms | **1,379.8 ms** (`1,897–1,942` others) | `0.33–1.84 s` / `1.66–2.34 s` |
| PyTorch (`cdist`) | 104.03 ms | skipped (`>4 GB` guard) | `0.11 s` / - |
| JAX (`jit`) | 155.61 ms | - | `6.20 s` / - |
| Numba (`@njit(parallel=True)`) | - | 2,328.1 ms | - / `4.06 s` |
| CuPy / NumPy (broadcast) | OOM (`309 GB`) | OOM (`309 GB`) | - |

---

## 3. Causal self-attention {#causal-self-attention}

*Source:* Parakeet [`causal_attention_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/master/examples/algebraic_gallery.py#L483) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py#L534)

Multi-head causal scaled dot-product attention at `8 × 16 × 4,096 × 64`
(`128` heads, `float32`). Materializing the full score matrix takes `8.59 GB`.
Parakeet compiles plain NumPy attention expressions into an online monoid tiled
kernel with causal interval tile pruning (skipping upper-triangular tiles).

* **NVIDIA A100 (TF32):** cuDNN-backed PyTorch SDPA (**12.73 ms**) and
  `torch.compile` (`12.80 ms`) lead, followed by JAX `jit` (`26.41 ms`) and
  Parakeet (`30.96 ms` helpers / `31.06 ms` NumPy), `4.2×` faster than CuPy
  (`129.24 ms`).
* **32-core CPU (matched shape):** **Parakeet NumPy leads at 3,090.4 ms**
  (`3,224 ms` helpers, `5,539 ms` `par.*`), running `31.1×` faster than PyTorch
  CPU SDPA (`96,226 ms`), while NumPy hits the `> 4 GB` OOM guard (`8.6 GB`).

<figure markdown="span">
  ![Causal self-attention: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-causal-gpu-cpu.svg)
  <figcaption><strong>Figure 5.</strong> Causal self-attention (8 × 16 × 4,096 × 64, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). Parakeet's online monoid tiling avoids allocating the 8.6 GB score matrix.</figcaption>
</figure>

| Implementation (`8 × 16 × 4,096 × 64`, float32) | A100 GPU (TF32) | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| PyTorch SDPA / `torch.compile` | **12.73 ms** / 12.80 ms | 96,226.2 ms | `0.08–0.13 s` / `100.9 s` |
| JAX (`jit`) | 26.41 ms | - | `3.35 s` / - |
| Parakeet (helpers / NumPy / `par.*`) | 30.96 / 31.06 ms | **3,090.4 ms** (`3,224` / `5,539`) | `0.35–2.06 s` / `3.20–6.97 s` |
| CuPy / NumPy (broadcast) | 129.24 ms | OOM guard (`8.6 GB`) | `5.22 s` / - |

---

## 4. GBDT histogram split and decision-tree training {#gbdt-histogram-split-and-decision-tree-training}

*Source:* Parakeet [`gbdt_split_numpy` / `comp` / `par` / `loop`](https://github.com/iskandr/parakeet/blob/master/examples/algebraic_gallery.py#L293) and [`fit_cudatree_gbdt`](https://github.com/iskandr/parakeet/blob/master/examples/cudatree_gbdt.py#L311) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py#L534) and [`benchmarks/tree_models.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/tree_models.py#L65)

### Gradient/Hessian histogram and best split (`40,000,000 × 256` bins)

Scatter-adding `40 million` gradients and Hessians into `256` histogram bins,
running inclusive prefix scans, and selecting the argmax split gain.

* **NVIDIA A100:** JAX `jit` (**13.14 ms**) and `torch.compile` (`13.24 ms`)
  lead narrowly, with Parakeet comprehension, NumPy, and loop styles tying right
  behind at `13.47–13.49 ms` (within 2.5% of JAX) and `2.0×` faster than
  PyTorch `scatter_add` (`26.34 ms`) and CuPy (`26.36 ms`).
* **32-core CPU (matched shape):** Parallel Numba leads (**9.31 ms**, faster
  than the A100 GPU on this memory-bandwidth histogram!), followed closely by
  Parakeet `par.*` (`13.21 ms`, matching the A100 GPU) and Parakeet
  comprehension/loop/NumPy (`17.88–18.20 ms`), ahead of Numba 1T (`44.73 ms`),
  PyTorch scatter (`69.01 ms`), and NumPy (`120.03 ms`).

<figure markdown="span">
  ![GBDT histogram split: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-split-gpu-cpu.svg)
  <figcaption><strong>Figure 6.</strong> GBDT gradient/Hessian histogram accumulation and best split (40,000,000 × 256 bins, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom).</figcaption>
</figure>

| Implementation (`40,000,000 × 256`, float32) | A100 GPU | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| JAX (`jit`) | **13.14 ms** | - | `0.17 s` / - |
| `torch.compile` | 13.24 ms | - | `1.12 s` / - |
| Numba (parallel / 1T) | - | **9.31 ms** / 44.73 ms | - / `2.59 s` |
| Parakeet (best style: comp/NumPy GPU, `par.*` CPU) | 13.47 ms (`13.47–17.26`) | 13.21 ms (`17.88–18.20` others) | `0.27–0.41 s` / `0.28–0.35 s` |
| PyTorch (`scatter_add`) | 26.34 ms | 69.01 ms | `0.07 s` / `0.10 s` |
| CuPy / NumPy | 26.36 ms | 120.03 ms | `0.97 s` / `0.12 s` |

### GBDT decision-tree training (`50,000 × 16`, depth 6, CPU-only)

*(CPU-only: recursive per-node split-queue tree construction targets host CPU.)*

Comparing Parakeet's compiled pure-BFS and adaptive BFS→DFS histogram tree
builders (with sibling histogram subtraction) against C++ XGBoost, LightGBM,
and scikit-learn's Cython `HistGradientBoosting` (`50,000 × 16`, 32 bins, depth
6). C++ XGBoost (`4.76 / 4.74 ms`) and LightGBM (`5.42 / 8.33 ms`) lead;
Parakeet reaches `16.55 / 8.80 ms`, running `4.6–7.6×` faster than scikit-learn
`HistGB` (`84.93 / 67.02 ms`).

<figure markdown="span">
  ![CPU GBDT tree training on balanced dataset, 32-core CPU](assets/bench-trees-balanced-cpu32.svg)
  <figcaption><strong>Figure 7.</strong> Single depth-6 GBDT tree on a balanced 50,000 × 16 dataset (32 cores). XGBoost (4.76 ms) and LightGBM (5.42 ms) lead; Parakeet BFS→DFS (16.55 ms) runs 5.1× faster than scikit-learn HistGB (84.93 ms).</figcaption>
</figure>

<figure markdown="span">
  ![CPU GBDT tree training on skewed dataset, 32-core CPU](assets/bench-trees-skewed-cpu32.svg)
  <figcaption><strong>Figure 8.</strong> Single depth-6 GBDT tree on a skewed 50,000 × 16 dataset (32 cores). XGBoost (4.74 ms) and LightGBM (8.33 ms) lead; Parakeet pure BFS (8.80 ms) lands close to LightGBM and 7.6× faster than scikit-learn HistGB (67.02 ms).</figcaption>
</figure>

---

## 5. Linear cross-entropy {#linear-cross-entropy}

*Source:* Parakeet [`cross_entropy_numpy` / `helpers` / `par`](https://github.com/iskandr/parakeet/blob/master/examples/algebraic_gallery.py#L617) · Comparators [`benchmarks/release_comparison.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/release_comparison.py#L534)

Fused projection plus cross-entropy loss (`cross_entropy(H @ W, targets)`) at
`16,384 × 512 × 65,536` (`float32`). Materializing the full logits matrix
allocates `4.29 GB`. Parakeet's online log-sum-exp tiling avoids the logit
buffer completely (`O(M)` memory).

* **NVIDIA A100 (TF32):** `torch.compile` (**12.79 ms**), JAX `jit`
  (`15.82 ms`), and PyTorch eager (`21.71 ms`) lead via cuBLAS/Triton GEMMs
  that materialize the `4.29 GB` logit tensor. Parakeet's zero-logit-buffer
  online TF32 kernel runs in `41.75 ms` (`41.96 ms` NumPy), `1.84×` faster than
  CuPy (`76.91 ms`).
* **32-core CPU (matched shape):** PyTorch BLAS SGEMM + cross-entropy leads
  (**799.1 ms**), ahead of Parakeet's online tiled kernel (`8,292 ms` helpers /
  `9,019 ms` NumPy, which avoids the `4.29 GB` logit buffer). NumPy hits the
  `> 4 GB` OOM guard.

<figure markdown="span">
  ![Linear cross-entropy: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-cce-gpu-cpu.svg)
  <figcaption><strong>Figure 9.</strong> Linear cross-entropy (16,384 × 512 × 65,536, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). Parakeet avoids the 4.29 GB logit buffer on both devices.</figcaption>
</figure>

| Implementation (`16,384 × 512 × 65,536`, float32) | A100 GPU (TF32) | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| `torch.compile` | **12.79 ms** | - | `2.08 s` / - |
| JAX (`jit`) | 15.82 ms | - | `4.43 s` / - |
| PyTorch (`cross_entropy`) | 21.71 ms | **799.08 ms** | `0.02 s` / `0.87 s` |
| Parakeet (helpers / NumPy, 0 logit buffer) | 41.75 / 41.96 ms | 8,292.3 / 9,018.8 ms | `0.27–1.77 s` / `8.57–11.34 s` |
| CuPy / NumPy | 76.91 ms | OOM guard (`4.3 GB`) | `0.67 s` / - |

---

## 6. End-to-end nanoGPT training and CUDA compiler backends {#end-to-end-nanogpt-training-nvidia-a100}

*Source:* Parakeet [`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/master/examples/nanogpt.py#L47) and [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/nanogpt_bench.py#L179) · Comparators [`bench_torch` / `bench_jax`](https://github.com/iskandr/parakeet/blob/master/benchmarks/nanogpt_bench.py#L369)

Each training step executes the full forward pass, reverse-mode
backpropagation, and compiled Adam update (`par.optim.adam_step`) across the
exact same model sizes on both **NVIDIA A100 GPU** and **32-core CPU**, checking
exact loss agreement before timing. Parakeet compiles every GEMM, online
attention forward/backward kernel, LayerNorm, and Adam update natively with
**zero cuBLAS or host BLAS/MKL calls**.

* **nanoGPT Large (`B=32, T=256, C=384, L=6, H=6`):**
  * **NVIDIA A100:** `torch.compile` TF32 (**14.98 ms**), `torch.compile` SDPA
    TF32 (`19.86 ms`), and JAX `jit` TF32 (`21.97 ms`) lead via cuBLAS/cuDNN and
    autotuned Triton GEMMs. Parakeet functional TF32 runs in `34.04 ms` (`37.82 ms`
    for `par.nn.Module`), running faster than `torch.compile` FP32 (`44.74 ms`),
    JAX `jit` FP32 (`48.44 ms`), and PyTorch eager FP32 (`52.97 ms`).
  * **32-core CPU (matched shape):** PyTorch eager FP32 leads (**823.7 ms**) via
    oneDNN/MKL GEMMs, followed by JAX `jit` FP32 (`944.0 ms`) and `torch.compile`
    FP32 (`959.1 ms`). Parakeet functional FP32 runs in `1,755.4 ms`
    (`1,908.3 ms` for `par.nn.Module`) with zero BLAS library calls.
* **nanoGPT Medium (`B=32, T=128, C=256, L=4, H=4`):**
  * **NVIDIA A100:** `torch.compile` SDPA TF32 (**5.30 ms**), `torch.compile`
    TF32 (`5.55 ms`), JAX `jit` TF32 (`8.49 ms`), and `torch.compile` FP32
    (`8.80 ms`) lead; Parakeet `par.nn.Module` TF32 (`12.65 ms`) and functional
    TF32 (`13.16 ms`) both run ahead of PyTorch eager FP32 (`14.02 ms`) and JAX
    `jit` FP32 (`14.88 ms`).
  * **32-core CPU (matched shape):** `torch.compile` FP32 leads (**118.6 ms**),
    followed by PyTorch eager FP32 (`189.4 ms`), JAX `jit` FP32 (`209.3 ms`),
    Parakeet functional FP32 (`391.2 ms`), and `par.nn.Module` FP32 (`445.0 ms`).
* **nanoGPT Small (`B=16, T=64, C=128, L=2, H=4`):**
  * **NVIDIA A100:** JAX `jit` FP32 (**2.58 ms**) and `torch.compile` (`2.98-3.07 ms`)
    lead; Parakeet functional TF32 (`4.00 ms`) edges out JAX `jit` TF32 (`4.18 ms`)
    and runs `1.86×` faster than PyTorch eager FP32 (`7.44 ms`).
  * **32-core CPU (matched shape):** JAX `jit` FP32 leads (**26.17 ms**),
    followed by `torch.compile` FP32 (`45.02 ms`), Parakeet `par.nn.Module` FP32
    (`46.54 ms`), Parakeet functional FP32 (`46.61 ms`, `1.39×` faster than
    PyTorch eager), and PyTorch eager FP32 (`64.61 ms`).

<figure markdown="span">
  ![nanoGPT large training step: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-nanogpt-large-a100.svg)
  <figcaption><strong>Figure 10.</strong> End-to-end nanoGPT Large training step (B=32, T=256, C=384, L=6, H=6; forward + backward + Adam) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). Parakeet compiles all GEMMs, attention, LayerNorm, and Adam natively with zero cuBLAS or BLAS/MKL calls.</figcaption>
</figure>

<figure markdown="span">
  ![nanoGPT medium training step: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-nanogpt-med-a100.svg)
  <figcaption><strong>Figure 11.</strong> End-to-end nanoGPT Medium training step (B=32, T=128, C=256, L=4, H=4; forward + backward + Adam) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom).</figcaption>
</figure>

| Implementation (NVIDIA A100, `suite-a100.json`) | Large (`L=6`) | Medium (`L=4`) | Small (`L=2`) | Large compile |
|---|---:|---:|---:|---:|
| `torch.compile` (TF32) | **14.98 ms** | 5.55 ms | 3.02 ms | 27.8 s |
| `torch.compile` (SDPA, TF32) | 19.86 ms | **5.30 ms** | 3.07 ms | 0.03 s (warm cache) |
| JAX (`jit`, TF32) | 21.97 ms | 8.49 ms | 4.18 ms | **15.2 s** |
| Parakeet (functional, TF32, zero cuBLAS) | 34.04 ms | 13.16 ms | 4.00 ms | 57.2 s |
| Parakeet (`par.nn.Module`, TF32) | 37.82 ms | 12.65 ms | 5.02 ms | 61.1 s |
| `torch.compile` (FP32) | 44.74 ms | 8.80 ms | 2.98 ms | 31.0 s |
| JAX (`jit`, FP32) | 48.44 ms | 14.88 ms | **2.58 ms** | 35.6 s |
| PyTorch (eager, FP32) | 52.97 ms | 14.02 ms | 7.44 ms | **0.18 s** |
| Parakeet (functional, FP32) | 113.17 ms | 27.35 ms | 5.42 ms | 63.2 s |

| Implementation (32-core CPU, `suite-cpu32.json`) | Large (`L=6`) | Medium (`L=4`) | Small (`L=2`) | Large compile |
|---|---:|---:|---:|---:|
| PyTorch (eager, FP32, oneDNN/MKL) | **823.7 ms** | 189.4 ms | 64.61 ms | **1.83 s** |
| JAX (`jit`, FP32) | 944.0 ms | 209.3 ms | **26.17 ms** | 2.06 s |
| `torch.compile` (FP32) | 959.1 ms | **118.6 ms** | 45.02 ms | 21.8 s |
| Parakeet (functional, FP32, zero BLAS) | 1,755.4 ms | 391.2 ms | 46.61 ms | 55.2 s |
| Parakeet (`par.nn.Module`, FP32, zero BLAS) | 1,908.3 ms | 445.0 ms | 46.54 ms | 60.5 s |

### CUDA compiler backends: NVRTC vs. `nvcc -O3` vs. direct PTX {#cuda-compiler-backends-nvrtc-vs-nvcc-o3-vs-direct-ptx}

*Source:* Parakeet [`parakeet/backends/ptx.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/ptx.py) and [`CuPyDriver`](https://github.com/iskandr/parakeet/blob/master/parakeet/backends/cuda.py#L613) · Runner [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/nanogpt_bench.py#L270)

Parakeet supports three selectable CUDA code-generation pipelines via
`par.config.cuda_compiler`: `"nvrtc"` (default), `"nvcc"` (standalone
`nvcc -O3`), and `"ptx"` (Parakeet's direct SSA PTX 7.8 emitter loaded via
`cuModuleLoadDataEx`, falling back to NVRTC for libm and tensor-core kernels).
Figure 12 separates cold compile time (left, seconds) from warmed step runtime
(right, milliseconds): NVRTC (`13.66 ms`) and `nvcc -O3` (`13.68 ms`) tie within
0.2%, while direct PTX cuts cold compile time by 13.4% (`23.4 s` vs. `27.0 s`
NVRTC and `26.6 s` `nvcc`) at `16.00 ms` warmed runtime.

<figure markdown="span">
  ![CUDA compiler backends on A100: cold compile time vs. warmed runtime](assets/bench-a100-compilers-med.svg)
  <figcaption><strong>Figure 12.</strong> Direct PTX vs. NVRTC vs. standalone <code>nvcc -O3</code> on medium nanoGPT (NVIDIA A100, TF32), plotting cold compile time (left, seconds) separately from warmed step runtime (right, milliseconds).</figcaption>
</figure>

---

## 7. 2D bilateral image filter {#2d-bilateral-image-filter}

<a id="diverse-algorithms-24-core-epyc-and-nvidia-a100"></a>

*Source:* Parakeet [`bilateral_filter_par` / `comp`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py#L139) · Comparators [`bench_bilateral`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py#L270)

Nonlinear edge-preserving spatial + range Gaussian stencil at `6,144 × 6,144`
(`37.7 million` pixels, `13 × 13` window, `float32`).

* **NVIDIA A100:** `torch.compile` leads warmed runtime (**16.37 ms**, after a
  `101.2 s` cold compile), followed by JAX `jit` (`22.79 ms`, `6.07 s` compile)
  and Parakeet's 2D comprehension compiled to a single CUDA kernel (`30.34 ms`,
  **0.45 s cold compile**, `225×` faster compile than `torch.compile`), `9.9×`
  faster than PyTorch eager (`301.56 ms`).
* **32-core CPU (matched shape):** Parallel Numba (**1,115.6 ms**) and Parakeet
  2D comprehension (`1,123.3 ms`, within 0.7%) lead, running `2.4×` faster than
  JAX CPU (`2,737 ms`) and `14.8×` faster than PyTorch (`16,673 ms`).

<figure markdown="span">
  ![2D bilateral image filter: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-bilateral-gpu-cpu.svg)
  <figcaption><strong>Figure 13.</strong> 2D bilateral image filter (6,144 × 6,144, 13×13 window, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom).</figcaption>
</figure>

| Implementation (`6,144 × 6,144`, `13×13`, float32) | A100 GPU | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| `torch.compile` | **16.37 ms** | - | `101.2 s` / - |
| JAX (`jit`) | 22.79 ms | 2,736.9 ms | `6.07 s` / `3.82 s` |
| Parakeet (2D comprehension / `par.parfor`) | 30.34 ms | 1,123.3 / 1,217.3 ms | **`0.45 s`** / **`1.29 s`** |
| Numba (`@njit(parallel=True)`) | - | **1,115.6 ms** | - / `2.12 s` |
| PyTorch (eager shifted stencil) | 301.56 ms | 16,672.9 ms | `0.40 s` / `17.3 s` |

---

## 8. Sinkhorn optimal transport {#sinkhorn-optimal-transport}

*Source:* Parakeet [`sinkhorn_precomp_numpy` / `sinkhorn_online_par`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py#L221) · Comparators [`bench_sinkhorn`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py#L436)

Log-stabilized entropic optimal transport over `4,096 × 4,096` points in
`D = 16`, `60` Sinkhorn iterations (`float32`).

* **NVIDIA A100:** JAX `jit` leads (**12.31 ms**), followed by `torch.compile`
  (`19.78 ms`, `27.5 s` compile). Parakeet precomputed-cost CUDA runs in
  `42.36 ms` (`1.88 s` compile), ahead of PyTorch eager (`46.38 ms`), while the
  zero-cost-matrix streaming `O(N)` variant runs in `1,175 ms`.
* **32-core CPU (matched shape):** **Parakeet precomputed-cost leads at 811.2 ms**,
  ahead of Numba online (`1,226 ms`), Parakeet streaming `O(N)` (`1,269 ms`),
  JAX CPU (`3,048 ms`), PyTorch (`3,889 ms`), and SciPy `cdist + logsumexp`
  (`24,031 ms`, `29.6×` slower).

<figure markdown="span">
  ![Sinkhorn optimal transport: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-sinkhorn-gpu-cpu.svg)
  <figcaption><strong>Figure 14.</strong> Log-stabilized Sinkhorn optimal transport (4,096 × 4,096, D=16, 60 iters, float32) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom).</figcaption>
</figure>

| Implementation (`4,096 × 4,096`, `D=16`, 60 iters) | A100 GPU | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| JAX (`jit`) | **12.31 ms** | 3,047.7 ms | `3.34 s` / `2.92 s` |
| `torch.compile` | 19.78 ms | - | `27.52 s` / - |
| Parakeet (precomputed `C` / online `O(N)`) | 42.36 / 1,175.2 ms | **811.16 ms** / 1,269.4 ms | `1.88 s` / `1.41 s` |
| PyTorch (eager) | 46.38 ms | 3,888.8 ms | `0.27 s` / `3.84 s` |
| Numba (parallel online) | - | 1,225.5 ms | - / `3.29 s` |
| SciPy (`cdist + logsumexp`) | - | 24,031.3 ms | - / `25.32 s` |

---

## 9. Lorenz-63 RK4 chaotic ODE ensemble {#lorenz-63-rk4-chaotic-ode-ensemble}

*Source:* Parakeet [`lorenz_rk4_par` / `lorenz_rk4_numpy`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py#L548) · Comparators [`bench_lorenz`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py#L1011)

Integrating `2,000,000` independent 3D Lorenz chaotic trajectories for `500`
fourth-order Runge-Kutta steps (`float64`). Because `par.parfor` keeps each
trajectory's `(x, y, z)` state in scalar registers across all 500 steps with
zero intermediate global memory writes, **Parakeet leads on both GPU and CPU**:

* **NVIDIA A100:** **Parakeet `par.parfor` leads at 11.61 ms** (`0.27 s` cold
  compile), `3.0×` faster than JAX `jit + fori_loop` (`34.43 ms`) and `75×`
  faster than PyTorch eager (`875.0 ms`).
* **32-core CPU (matched shape):** **Parakeet `par.parfor` leads at 642.4 ms**,
  ahead of parallel Numba (`681.0 ms`), `8.0×` faster than JAX CPU
  (`5,107 ms`), `14.2×` faster than PyTorch (`9,102 ms`), and `45.9×` faster
  than vectorized NumPy (`29,486 ms`).

<figure markdown="span">
  ![Lorenz-63 RK4 chaotic ODE ensemble: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-lorenz-gpu-cpu.svg)
  <figcaption><strong>Figure 15.</strong> Lorenz-63 RK4 chaotic ODE ensemble (2,000,000 trajectories × 500 steps, float64) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). Parakeet leads on both devices.</figcaption>
</figure>

| Implementation (`2,000,000 × 500` steps, float64) | A100 GPU | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| Parakeet (`par.parfor`) | **11.61 ms** | **642.41 ms** | `0.27 s` / `0.93 s` |
| Numba (`@njit(parallel=True)`) | - | 680.98 ms | - / `1.23 s` |
| JAX (`jit + fori_loop`) | 34.43 ms | 5,107.0 ms | `0.18 s` / `5.24 s` |
| PyTorch (vectorized RK4) | 874.97 ms | 9,101.7 ms | `0.88 s` / `10.55 s` |
| Parakeet (NumPy vectorized) / NumPy | - | 17,575.6 / 29,486.2 ms | - / `22.5–28.8 s` |

---

## 10. L2-regularized logistic regression {#l2-regularized-logistic-regression}

*Source:* Parakeet [`logreg_train_fused_par` / `manual` / `grad`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py#L339) · Comparators [`bench_logreg`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py#L589)

End-to-end training loop (`250,000 × 256`, `float64`, `50` full-batch gradient
descent steps) comparing automatic differentiation (`par.value_and_grad`, JAX
`value_and_grad`, PyTorch autograd), closed-form vectorized gradients (`@`), and
a single-pass `par.parfor` loop, plus `scikit-learn` L-BFGS on CPU.

* **NVIDIA A100:** JAX `jit + value_and_grad` (**31.07 ms**) and PyTorch
  autograd (`35.11 ms`) lead via cuBLAS DGEMV. Parakeet CUDA (zero cuBLAS) runs
  in `72.78 ms` (closed-form grad) and `76.40 ms` (`par.value_and_grad`, within 5%
  of closed-form gradients).
* **32-core CPU (matched shape):** Parallel chunked Numba leads (**127.8 ms**),
  followed by `scikit-learn` L-BFGS (`1,189 ms`) and Parakeet's fused 1-pass
  `parfor` (`1,351 ms`). Among autodiff implementations, JAX (`3,887 ms`) and
  Parakeet `par.value_and_grad` (`4,367 ms`) both outperform PyTorch autograd
  (`7,140 ms`).

<figure markdown="span">
  ![L2-regularized logistic regression: NVIDIA A100 GPU vs 32-core CPU](assets/bench-suite-logreg-gpu-cpu.svg)
  <figcaption><strong>Figure 16.</strong> L2-regularized logistic regression (250,000 × 256, float64, 50 full-batch GD steps) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom).</figcaption>
</figure>

| Implementation (`250,000 × 256`, 50 steps, float64) | A100 GPU | 32-core CPU | Cold compile (GPU / CPU) |
|---|---:|---:|---:|
| JAX (`jit + value_and_grad`) | **31.07 ms** | 3,887.3 ms | `0.47 s` / `4.21 s` |
| PyTorch (autograd GD) | 35.11 ms | 7,140.4 ms | `0.11 s` / `8.22 s` |
| Numba (1-pass parallel) | - | **127.79 ms** | - / `1.61 s` |
| `scikit-learn` (L-BFGS solver) | - | 1,189.0 ms | - / `0.75 s` |
| Parakeet (fused 1-pass `parfor` / closed-form grad / `value_and_grad`) | 72.78 / 76.40 ms | 1,351.1 / 4,805.5 / 4,366.8 ms | `0.72–0.80 s` / `1.75–5.38 s` |
| NumPy (vectorized GD) | - | 4,150.2 ms | - / `4.30 s` |

---

## 11. Sparse graph and sequence dynamic programming {#sparse-graph-and-sequence-dynamic-programming}

*Source:* Parakeet [`pagerank_csr_par`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py#L61) · [`dtw_batch_par` / `viterbi_batch_par`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py#L422) · Comparators [`benchmarks/diverse_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/diverse_suite.py#L138)

*(CPU-only: irregular CSR scatter-gather and per-sequence dynamic-programming traceback buffers target CPU.)*

Three irregular CPU workloads from [`examples/diverse_algorithms.py`](https://github.com/iskandr/parakeet/blob/master/examples/diverse_algorithms.py)
(CSR sparse matrix-vector PageRank, batched Dynamic Time Warping, and batched
log-space HMM Viterbi decoding) measured on both 32-core CPU (`suite-cpu32.json`)
and 24-core Colab EPYC (`colab-epyc24-diverse.json`).

* **Sparse PageRank (`100k` nodes, `2M` edges, 25 iters):** Parallel Numba
  leads (`14.62 ms` on 32T / `9.61 ms` on 24T EPYC); Parakeet's 1-line
  comprehension runs in `18.83 ms` (32T) / `12.04 ms` (24T), `2.9–5.5×` faster
  than `scipy.sparse` CSR (`54.00 / 65.72 ms`) and `9–10×` faster than JAX
  `segment_sum` (`172.4 / 123.2 ms`).
* **Batched DTW (`1,000 × 128`) &amp; HMM Viterbi (`2,000 × 128 × 16`):**
  **Parakeet `par.parfor` leads both**, running `1.6–3.2×` faster than parallel
  Numba (`1.87 vs 6.01 ms` on DTW 32T; `3.76 vs 5.96 ms` on Viterbi 32T) and
  `13.7–32.5×` faster than JAX `lax.scan`.

<figure markdown="span">
  ![Sparse graph PageRank on 24-core EPYC](assets/bench-diverse-pagerank-epyc24.svg)
  <figcaption><strong>Figure 17.</strong> Sparse graph PageRank (100,000 nodes, 2,000,000 edges, 25 CSR SpMV iterations, 24-core Colab EPYC). On 32-core CPU: Numba 14.62 ms, Parakeet comprehension 18.83 ms, PyTorch CSR 20.82 ms, SciPy CSR 54.00 ms, JAX 172.4 ms.</figcaption>
</figure>

<figure markdown="span">
  ![Batched dynamic time warping on 24-core EPYC](assets/bench-diverse-dtw-epyc24.svg)
  <figcaption><strong>Figure 18.</strong> Batched exact Dynamic Time Warping (1,000 pairs × length 128, 24-core Colab EPYC). On 32-core CPU: Parakeet 1.87 ms, Numba 6.01 ms, JAX 60.9 ms, PyTorch 267 ms, NumPy 1,094 ms.</figcaption>
</figure>

<figure markdown="span">
  ![Batched HMM Viterbi decoding on 24-core EPYC](assets/bench-diverse-viterbi-epyc24.svg)
  <figcaption><strong>Figure 19.</strong> Batched log-space HMM Viterbi decoding (2,000 sequences × 128 steps × 16 states, 24-core Colab EPYC). On 32-core CPU: Parakeet 3.76 ms, Numba 5.96 ms, JAX 51.6 ms, PyTorch 124 ms, NumPy 409 ms.</figcaption>
</figure>

| Workload | 32-core CPU (Parakeet / Numba / JAX / other) | 24-core EPYC (Parakeet / Numba / JAX / other) |
|---|---|---|
| Sparse PageRank (`100k`, `2M` edges) | `18.83` / **14.62** / `172.4` / SciPy `54.00 ms` | `12.04` / **9.61** / `123.2` / SciPy `65.72 ms` |
| Batched DTW (`1,000 × 128`) | **1.87** / `6.01` / `60.91` / PyTorch `267.0 ms` | **2.63** / `6.00` / `92.70` / PyTorch `141.4 ms` |
| Batched HMM Viterbi (`2,000 × 128 × 16`) | **3.76** / `5.96` / `51.61` / PyTorch `123.8 ms` | **5.06** / `11.98` / `25.03` / PyTorch `43.30 ms` |

---

## 12. Scientific computing (Numba benchmark suite) {#scientific-computing-numba-benchmark-suite-32-core-cpu}

*Source:* Parakeet [`black_scholes` / `mandelbrot` / `nbody` / `jacobi` / `ema` / `kmeans`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py#L55) · Comparators [`benchmarks/scientific_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/scientific_suite.py#L384)

Six classic scientific computing kernels timed at identical shapes on both
NVIDIA A100 GPU (`suite-a100-scibio.json`) and 32-core CPU
(`modal-cpu32-scientific.json`) against `torch.compile`, JAX `jit`, Numba,
NumPy, SciPy, PyTorch, and scikit-learn.

<figure markdown="span">
  ![Black-Scholes option pricing: NVIDIA A100 GPU vs 32-core CPU](assets/bench-sci-blackscholes-gpu-cpu.svg)
  <figcaption><strong>Figure 20.</strong> Black-Scholes European call pricing (2,000,000 float64 options) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, <code>torch.compile</code> leads (0.114 ms), followed by Parakeet NumPy/comp/map (0.218–0.225 ms), ahead of JAX <code>jit</code> (0.278 ms) and PyTorch eager (0.629 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Mandelbrot set: NVIDIA A100 GPU vs 32-core CPU](assets/bench-sci-mandelbrot-gpu-cpu.svg)
  <figcaption><strong>Figure 21.</strong> Mandelbrot escape-time grid (1,024 × 1,024, 100 max iterations) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). Parakeet leads on both tiers: 0.180 ms on A100 (21.8× faster than JAX <code>jit</code> at 3.93 ms) and 4.33 ms on 32-core CPU (ahead of parallel Numba at 6.94 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Direct N-body gravitational force: NVIDIA A100 GPU vs 32-core CPU](assets/bench-sci-nbody-gpu-cpu.svg)
  <figcaption><strong>Figure 22.</strong> Direct N-body gravitational acceleration (4,096 bodies, 16.8M pairs) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, JAX (0.402 ms) and <code>torch.compile</code> (0.431 ms) lead ahead of Parakeet <code>par.parfor</code> (1.88 ms); on CPU, Numba (2.18 ms) leads ahead of Parakeet (3.36 ms).</figcaption>
</figure>

<figure markdown="span">
  ![2D 5-point Jacobi stencil: NVIDIA A100 GPU vs 32-core CPU](assets/bench-sci-jacobi-gpu-cpu.svg)
  <figcaption><strong>Figure 23.</strong> 2D 5-point Jacobi PDE stencil (1,024 × 1,024 grid, 20 steps) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, <code>torch.compile</code> leads (0.249 ms), followed by Parakeet comprehension (0.705 ms) and NumPy (0.838 ms), 2.3–2.7× faster than JAX <code>jit</code> (1.93 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Exponential moving average parallel scan: NVIDIA A100 GPU vs 32-core CPU](assets/bench-sci-ema-gpu-cpu.svg)
  <figcaption><strong>Figure 24.</strong> Exponential moving average (10,000,000 float32 samples) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, JAX <code>associative_scan</code> leads (0.720 ms), followed by Parakeet <code>par.scan</code> (1.41 ms); on CPU, Parakeet's chunkwise parallel scan leads (17.66 ms).</figcaption>
</figure>

<figure markdown="span">
  ![K-means Lloyd iteration: NVIDIA A100 GPU vs 32-core CPU](assets/bench-sci-kmeans-gpu-cpu.svg)
  <figcaption><strong>Figure 25.</strong> K-means Lloyd step (200,000 × 32 points, K = 64 centroids) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, <code>torch.compile</code> (0.353 ms) and JAX (0.863 ms) lead ahead of Parakeet (3.70 ms); on CPU, Numba (10.69 ms) leads ahead of Parakeet (16.62 ms) and scikit-learn (63.19 ms).</figcaption>
</figure>

| Workload (matched shape) | A100 GPU (Parakeet / fastest comparator) | 32-core CPU (Parakeet / fastest comparator) |
|---|---:|---:|
| Black-Scholes (`2M` float64) | 0.218 ms / **0.114 ms** (`torch.compile`); JAX `0.278` | 5.04 ms / **3.50 ms** (Numba); NumPy `138.1` |
| Mandelbrot (`1,024²`, 100 iters) | **0.180 ms** / 3.93 ms (JAX `jit`) | **4.33 ms** / 6.94 ms (Numba) |
| Direct N-body (`4,096` bodies) | 1.88 ms / **0.402 ms** (JAX); `torch.compile` `0.431` | 3.36 ms / **2.18 ms** (Numba) |
| 2D Jacobi stencil (`1,024²`, 20 steps) | 0.705 ms / **0.249 ms** (`torch.compile`); JAX `1.93` | 9.48 ms / **2.14 ms** (Numba) |
| EMA scan (`10M` float32) | 1.41 ms / **0.720 ms** (JAX `associative_scan`) | **17.66 ms** / 31.64 ms (Numba 1T) |
| K-means Lloyd (`200K × 32`, `K=64`) | 3.70 ms / **0.353 ms** (`torch.compile`); JAX `0.863` | 16.62 ms / **10.69 ms** (Numba) |

---

## 13. Bioinformatics and structural biology {#bioinformatics-and-structural-biology-32-core-cpu}

*Source:* Parakeet [`myers` / `gotoh` / `kabsch_rmsd`](https://github.com/iskandr/parakeet/blob/master/examples/bio_algorithms.py#L192) · [`tanimoto` / `single_pass_pileup`](https://github.com/iskandr/parakeet/blob/master/examples/bio_gallery.py#L128) · [`dihedral_backbone` / `contact_map` / `fastq_kmers` / `rnaseq_quant`](https://github.com/iskandr/parakeet/blob/master/examples/bio_extended.py#L85) · [`stream_map_long_reads`](https://github.com/iskandr/parakeet/blob/master/examples/patro_longread_rna.py#L226) · [`run_isovar_parakeet`](https://github.com/iskandr/parakeet/blob/master/examples/isovar_assembly.py#L698) · Comparators [`benchmarks/bio_head_to_head.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/bio_head_to_head.py#L144) and [`benchmarks/isovar_bench.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/isovar_bench.py)

Comparing idiomatic Python and compiled Parakeet kernels against C/C++/Cython
genomics and cheminformatics libraries (`rapidfuzz`, `edlib`, `parasail`,
`Biopython`, `Biotite`, `RDKit`, `minimap2`, `salmon`) as well as Numba,
PyTorch, JAX, SciPy, and NumPy. Data-parallel workloads that run natively on
CUDA (`tanimoto`, `bam_pileup`, `ramachandran`, `contact_map`) are plotted as
combined NVIDIA A100 GPU + CPU charts; workloads relying on per-thread
temporary scratch arrays, ragged byte streams, or dynamic k-mer hash tables
(`myers`, `gotoh`, `kabsch`, `patro`, `fastq`, `rnaseq`, `isovar`) currently
run CPU-only. See [Bioinformatics](bioinformatics.md) for side-by-side code.

<figure markdown="span">
  ![Myers 64-bit edit distance latency on 32-core CPU](assets/bench-bio-myers-cpu32.svg)
  <figcaption><strong>Figure 26.</strong> Exact Levenshtein edit distance (1,000 × 256 bp, CPU-only: per-sequence 256-entry bit-vector table allocates inside <code>parfor</code>). Parallel Numba Myers leads (0.273 ms), followed by Parakeet Myers (0.921 ms), C++ <code>rapidfuzz</code> (5.80 ms), and <code>edlib</code> (8.12 ms). On 24-core EPYC, Parakeet Myers leads (0.645 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Affine-gap Gotoh alignment latency on 32-core CPU](assets/bench-bio-gotoh-cpu32.svg)
  <figcaption><strong>Figure 27.</strong> Affine-gap Gotoh global alignment (200 × 128 bp, CPU-only: per-pair DP traceback buffers allocate inside <code>parfor</code>). Score-only Numba leads (0.762 ms), followed by Parakeet score-only (1.31 ms) and full traceback (1.91 ms), ahead of <code>parasail</code> (13.86 ms), Biopython (16.93 ms), and Biotite (25.69 ms).</figcaption>
</figure>

<figure markdown="span">
  ![SSHash long-read RNA mapping latency on 32-core CPU](assets/bench-bio-rna-cpu32.svg)
  <figcaption><strong>Figure 28.</strong> Long-read RNA mapping (1.57 Mbp across 30 isoforms, CPU-only: ragged reads and SSHash k-mer table). Parakeet SSHash k-mer pseudoalignment reaches 955 Mbp/s (1.64 ms), contrasted against full splice-aware alignment in <code>minimap2</code> (119.1 ms MT).</figcaption>
</figure>

<figure markdown="span">
  ![2048-bit Tanimoto 1-NN search: NVIDIA A100 GPU vs 32-core CPU](assets/bench-bio-tanimoto-gpu-cpu.svg)
  <figcaption><strong>Figure 29.</strong> 2048-bit Morgan fingerprint Tanimoto 1-NN search (256 × 8,192 compounds) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, <code>torch.compile</code> float32 GEMM leads (0.896 ms), followed by Parakeet bit-packed tiled popcount (5.05 ms, zero N×M buffer); on CPU, Numba leads (2.37 ms) ahead of Parakeet (34.49 ms; 7.04 ms on EPYC), C++ RDKit (332.2 ms), and SciPy (8,614 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Batched Kabsch 3D protein RMSD latency on 32-core CPU](assets/bench-bio-kabsch-cpu32.svg)
  <figcaption><strong>Figure 30.</strong> Batched Kabsch 3D protein superposition and RMSD (2,000 × 128 CA atoms, CPU-only for Parakeet due to per-protein 3×3 scratch allocation; PyTorch GPU batched SVD runs in 2.90 ms on A100). On 32-core CPU, Parakeet comprehension leads (1.33 ms), ahead of PyTorch SVD (8.80 ms), NumPy (33.16 ms), and Biotite (33.22 ms).</figcaption>
</figure>

<figure markdown="span">
  ![6-channel BAM pileup: NVIDIA A100 GPU vs 32-core CPU](assets/bench-bio-pileup-gpu-cpu.svg)
  <figcaption><strong>Figure 31.</strong> Single-pass 6-channel BAM alignment pileup (2,000,000 alignments) on NVIDIA A100 GPU (top) vs. 32-core CPU (bottom). On A100, PyTorch <code>scatter_add</code> leads (1.02 ms) vs. Parakeet atomic scatter (36.21 ms); on CPU, Numba 1T leads (9.53 ms), followed by Parakeet 1T scatter (25.61 ms), ahead of PyTorch (42.46 ms) and NumPy (49.41 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Protein backbone Ramachandran dihedrals: NVIDIA A100 GPU vs 24-core EPYC](assets/bench-bio-ramachandran-gpu-cpu.svg)
  <figcaption><strong>Figure 32.</strong> Protein backbone Ramachandran dihedral angles (500 proteins × 256 residues) on NVIDIA A100 GPU (top) vs. 24-core Colab EPYC (bottom). On A100, <code>torch.compile</code> (0.136 ms) and JAX <code>jit</code> (0.328 ms) lead, followed by Parakeet <code>par.parfor</code> (0.459 ms) and NumPy (0.610 ms); on CPU, Numba leads (0.591 ms), followed by Parakeet comprehension (1.01 ms).</figcaption>
</figure>

<figure markdown="span">
  ![Protein C-alpha contact map: NVIDIA A100 GPU vs 24-core EPYC](assets/bench-bio-contact-gpu-cpu.svg)
  <figcaption><strong>Figure 33.</strong> Protein C-alpha contact map (4,096 atoms, d &lt; 8 Å) on NVIDIA A100 GPU (top) vs. 24-core Colab EPYC (bottom). On A100, PyTorch <code>cdist + nonzero</code> leads (1.01 ms), followed by Parakeet filtered comprehension (3.02 ms); on CPU, Parakeet's 3D cell list leads (0.925 ms), followed by its 4-line comprehension (2.01 ms) and Numba (2.89 ms).</figcaption>
</figure>

<figure markdown="span">
  ![FASTQ quality filter and canonical 21-mer counting on 24-core EPYC](assets/bench-bio-fastq-epyc24.svg)
  <figcaption><strong>Figure 34.</strong> FASTQ Q25 quality filtering + canonical 2-bit 21-mer counting (50,000 variable-length reads, ~7.5 Mbp, 24-core Colab EPYC). Parakeet rolling <code>parfor</code> (102.3 ms) and nested comprehension (120.2 ms) run 4.5–5.3× faster than Numba (538.7 ms) and 37–43× faster than Biotite (4,404 ms).</figcaption>
</figure>

<figure markdown="span">
  ![RNA-seq transcript quantification on 24-core EPYC](assets/bench-bio-rnaseq-epyc24.svg)
  <figcaption><strong>Figure 35.</strong> RNA-seq transcript quantification (100,000 reads × 120 isoforms, Pearson r &gt; 0.99, 24-core Colab EPYC). Parakeet in-memory rolling EC + EM runs in 8.07 ms, contrasted against full CLI <code>salmon quant</code> (236.8 ms, including disk FASTQ/output I/O) and <code>minimap2</code> + EM (2,205 ms).</figcaption>
</figure>

<figure markdown="span">
  ![OpenVax Isovar RNA-seq variant assembly and translation on 32-core CPU](assets/bench-bio-isovar-cpu32.svg)
  <figcaption><strong>Figure 35b.</strong> OpenVax Isovar RNA-seq variant assembly and mutant peptide translation (2,000 somatic loci × 50 reads = 100,000 reads, 75 bp, 32-core CPU). Parakeet <code>par.parfor</code> leads (4.09 ms, cold 1.32 s), running 2.4× faster than parallel Numba (9.87 ms, cold 10.80 s), 387× faster than the pure-Python reference (1,583 ms), and 2,464× faster than <code>openvax/isovar</code>'s Python <code>VariantSequenceCreator</code> (10,077 ms, which performs exhaustive multi-branch graph assembly over pre-partitioned <code>AlleleRead</code> objects).</figcaption>
</figure>

| Workload (24-core Colab EPYC / 32-core CPU) | Parakeet (fastest) | Parakeet (other styles) | Fastest comparator / baselines | Cold compile |
|---|---:|---:|---:|---:|
| Isovar RNA-seq assembly (`2k` loci, `100k` reads, 32T) | **4.09 ms** (`parfor`, 32T) | 20.77 ms (1T) | Numba par `9.87`; Python ref `1,583`; `isovar` `10,077 ms` | `1.32 s` |
| Edit distance (`1,000 × 256 bp`) | **0.645 ms** (Myers) | 4.20 ms (1T) / 8.63 ms (DP) | `rapidfuzz` `4.80`; Numba `5.99`; `edlib` `6.78 ms` | `0.14–0.29 s` |
| Affine-gap Gotoh (`200 × 128 bp`) | **0.817 ms** (score) | 1.50 ms (traceback) / 15.86 ms (1T) | Numba `6.00`; `parasail` `11.97`; Biopython `14.20 ms` | `0.23–0.44 s` |
| 2048-bit Tanimoto 1-NN (`256 × 8,192`) | **7.04 ms** (tiled) | 51.89 ms (1T) / 65.90 ms (loop) | Numba `8.99`; RDKit `262.9`; SciPy `7,381 ms` | `0.17–1.90 s` |
| Batched Kabsch 3D RMSD (`2,000 × 128`) | **0.831 ms** (`par.map`) | 0.943 ms (`comp`) / 11.41 ms (1T) | PyTorch SVD `8.90`; Biotite `24.54`; NumPy `29.08 ms` | `1.16–1.84 s` |
| 6-channel BAM pileup (`2M` reads) | 19.06 ms (loop, 1T) | 24.68 ms (1T) / 25.16 ms (24T) | **Numba 1T 7.56 ms**; PyTorch `17.37`; NumPy `36.14 ms` | `0.04–0.24 s` |
| Long-read RNA (`1.57 Mbp`, 30 tx) | **0.993 ms** (pseudoalign) | 8.87 ms (1T) | `minimap2` full align `94.86 ms` (MT) / `1,245 ms` (1T) | `0.39–0.44 s` |
| Backbone Ramachandran (`500 × 256`) | 1.01 ms (`comp`) | 1.17 ms (`parfor`) / 4.85 ms (NumPy) | **Numba par 0.591 ms**; PyTorch `10.18`; NumPy `34.40 ms` | `0.18–1.75 s` |
| C-alpha contact map (`4,096`, `8 Å`) | **0.925 ms** (cell list) | 2.01 ms (`comp`) / 4.15 ms (`filter_pairs`) | Numba `2.89`; SciPy `cKDTree` `6.05`; Biotite `7.39 ms` | `0.19–0.69 s` |
| FASTQ Q25 + 21-mers (`50k` reads) | **102.3 ms** (`parfor`) | 120.2 ms (`comp`) / 587.6 ms (1T) | Numba par `538.7`; Biotite `4,404 ms` | `0.46–0.88 s` |
| RNA-seq EM quant (`100k` × 120 tx) | **8.07 ms** (in-memory) | 72.17 ms (1T) / 83.81 ms (k-mer) | `salmon quant` CLI `236.8 ms` (disk I/O); `minimap2` `2,205 ms` | `0.52–0.65 s` |

---

## 14. Tabular / pandas and idiomatic Python styles {#tabular-pandas-and-idiomatic-python-styles}

*Source:* Parakeet [`parakeet/pandas.py`](https://github.com/iskandr/parakeet/blob/master/parakeet/pandas.py) · Comparators [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py#L289)

*(CPU-only: Arrow C Data Interface tables, variable-length string columns, and DataFrame joins run on CPU.)*

Measured across 11 workloads in [`benchmarks/pandas_suite.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/pandas_suite.py)
on both a **24-core Colab AMD EPYC 7B13** (`pandas 2.2.3`) and an **Apple M1
Pro** (10 cores, `pandas 2.3.3`). Eager `pandas` leads on two-key GroupBy via
its C hash table; `parakeet.pandas` and direct `pd.DataFrame`/`pd.Series`
ingest lead on 10 of 11 workloads (single-key GroupBy, joins, `merge_asof`,
time-series windows, `.str` pipelines, null-aware cleaning/ranking, `cut`
binning, `@par.record` classes, and GC-content).

<figure markdown="span">
  ![Filter and GroupBy 4-agg latency on 24-core EPYC](assets/bench-pandas-groupby-epyc24.svg)
  <figcaption><strong>Figure 36.</strong> Filter + GroupBy 4-agg (500,000 rows, 64 groups) on 24-core Colab EPYC.</figcaption>
</figure>

<figure markdown="span">
  ![Multi-key GroupBy latency on 24-core EPYC](assets/bench-pandas-multikey-epyc24.svg)
  <figcaption><strong>Figure 37.</strong> Multi-key GroupBy (500,000 rows, 512 groups) on 24-core Colab EPYC. Eager pandas leads (24.54 ms) via its C hash table.</figcaption>
</figure>

<figure markdown="span">
  ![merge_asof backward join latency on 24-core EPYC](assets/bench-pandas-asof-epyc24.svg)
  <figcaption><strong>Figure 38.</strong> Time-series <code>merge_asof(..., direction="backward")</code> + slippage (200k × 200k) on 24-core Colab EPYC.</figcaption>
</figure>

<figure markdown="span">
  ![EWM mean/std and expanding windows latency on 24-core EPYC](assets/bench-pandas-ewm-epyc24.svg)
  <figcaption><strong>Figure 39.</strong> <code>ewm(span=19)</code> mean/std and expanding windows (500,000 rows) on 24-core Colab EPYC.</figcaption>
</figure>

<figure markdown="span">
  ![String .str pipeline latency on 24-core EPYC](assets/bench-pandas-str-epyc24.svg)
  <figcaption><strong>Figure 40.</strong> Vectorized string <code>.str</code> pipeline (200,000 strings: <code>len</code>, <code>startswith</code>, <code>contains</code>, <code>upper</code>) on 24-core Colab EPYC.</figcaption>
</figure>

<figure markdown="span">
  ![Clean, clip, between, and rank latency on 24-core EPYC](assets/bench-pandas-clean-rank-epyc24.svg)
  <figcaption><strong>Figure 41.</strong> Null-aware <code>ffill().fillna(0)</code> + <code>clip</code> + <code>between</code> + average-tie <code>rank()</code> (200,000 rows, 10% nulls) on 24-core Colab EPYC.</figcaption>
</figure>

<figure markdown="span">
  ![cut binning and GroupBy latency on 24-core EPYC](assets/bench-pandas-cut-epyc24.svg)
  <figcaption><strong>Figure 42.</strong> Interval <code>cut</code> binning + GroupBy (500,000 rows, 10 bins) on 24-core Colab EPYC.</figcaption>
</figure>

<figure markdown="span">
  ![@par.record Portfolio class latency on 24-core EPYC](assets/bench-pandas-record-epyc24.svg)
  <figcaption><strong>Figure 43.</strong> Object-oriented <code>@par.record</code> <code>Portfolio</code> class (500,000 positions) on 24-core Colab EPYC (4.9× faster than eager Python + NumPy).</figcaption>
</figure>

| Workload | 24-core EPYC (`parakeet.pandas` / direct `pd` / eager `pandas`) | Apple M1 Pro (`parakeet.pandas` / direct `pd` / eager `pandas`) |
|---|---:|---:|
| Filter + GroupBy 4-Agg (`500k`, 64 groups) | **1.37** (NumPy) / 1.98 / 8.14 (dyn) / 10.28 (`pd.DF`) vs. 15.97 ms | **0.885** (NumPy) / 1.36 / 3.89 / 6.24 vs. 7.34 ms |
| Multi-Key GroupBy (`500k`, 512 groups) | 26.11 / 30.90 (`pd.DF`) vs. **24.54 ms** (`pandas`) | 11.46 / 14.39 vs. **11.09 ms** (`pandas`) |
| Left Join + Sort + Top-50 (`200k`, string col) | **9.68** / 11.08 (`pd.DF`) vs. 13.18 ms | **7.05** / 11.87 vs. 10.69 ms |
| `merge_asof` Backward Join (`200k × 200k`) | **2.39** / 4.46 (`pd.DF`) vs. 5.34 ms | **3.40** / 4.90 vs. 3.93 ms |
| Time-Series Rolling + EWM + Returns (`500k`) | **1.74** / 1.76 (`pd.Series`) vs. 42.72 ms | 2.02 / **1.95** vs. 31.07 ms |
| EWM(`span=19`) Mean/Std + Expanding (`500k`) | 4.03 / **4.03** (`pd.Series`) vs. 25.77 ms | 4.44 / **4.11** vs. 21.61 ms |
| String `.str` Pipeline (`200k`, 4 ops) | **1.15** / 1.33 (`pd Arrow`) vs. 16.98 (`pyarrow`) / 113.7 ms (`obj`) | **0.958** / 1.11 vs. 13.54 / 84.59 ms |
| Clean + Clip + Between + Rank (`200k`) | 6.46 / **5.80** (`pd Float64`) vs. 26.23 ms | **3.46** / 3.59 vs. 18.90 ms |
| `cut` Binning + GroupBy (`500k`, 10 bins) | **3.06** / 5.13 (`pd.DF`) vs. 17.70 ms | **3.25** / 5.52 vs. 15.79 ms |
| `@par.record` Portfolio (`500k` positions) | **0.319 ms** vs. 1.56 ms (`Python + NumPy`) | **0.163 ms** vs. 1.60 ms |
| Idiomatic GC-Content (`10M` DNA bases) | **0.721** (`Alphabet`) / 2.40 (set comp) vs. 6.01 ms (`NumPy`) | **1.60** (set comp) / 1.62 (`Alphabet`) vs. 6.45 ms |

---

## 15. Cold compile times (first call vs. warmed runtime) {#cold-compile-times-first-call-vs-warmed-runtime}

Every steady-state timing above excludes compilation. Starting from an isolated
empty cache (`PARAKEET_CACHE_DIR` cleared per stage), Parakeet compiles CPU
kernels in **0.2–0.7 s** via `clang`/`gcc` (1.6–11.4× faster than Numba's
parallel LLVM pipeline) and reuses binaries across shape changes in **2–10 ms**
thanks to rank/dtype specialization.

<figure markdown="span">
  ![Compile time vs. warmed runtime on 24-core EPYC diverse suite](assets/bench-pareto-diverse-epyc24.svg)
  <figcaption><strong>Figure 44.</strong> Cold compile time (s) vs. warmed runtime (ms) on 24-core Colab EPYC across 7 diverse algorithms (bottom-left is faster compile and faster run).</figcaption>
</figure>

<figure markdown="span">
  ![Compile time vs. warmed runtime on 32-core CPU scientific, bio, and array suites](assets/bench-pareto-cpu32-scibio.svg)
  <figcaption><strong>Figure 45.</strong> Cold compile time (s) vs. warmed runtime (ms) on 32-core CPU across 13 scientific, bioinformatics, and array benchmarks.</figcaption>
</figure>

<figure markdown="span">
  ![Compile time vs. warmed runtime on NVIDIA A100 GPU](assets/bench-pareto-a100-gpu.svg)
  <figcaption><strong>Figure 46.</strong> Cold compile time (s) vs. warmed runtime (ms) on NVIDIA A100 GPU across diverse GPU kernels and TF32 nanoGPT training.</figcaption>
</figure>

<figure markdown="span">
  ![Cold compile time and shape reuse on 32-core CPU array kernels](assets/bench-compile-cpu32-array.svg)
  <figcaption><strong>Figure 47.</strong> Cold first-call compile time and shape reuse on 32-core CPU array kernels: Parakeet compiles once per <code>(rank, dtype)</code> (0.25–0.54 s) and hits cache in 2–5 ms on resize vs. per-shape C++ compilation in PyKeOps (4.75–5.69 s).</figcaption>
</figure>

---

## 16. Unified suite, methodology, and raw data {#hardware-methodology-and-raw-data}

### Running the unified benchmark suite

Both hardware tiers (`--scale suite`) can be reproduced end-to-end from a
single command on either **Google Colab** or **Modal**:

```bash
# List all registered benchmarks and their GPU/CPU support:
python -m benchmarks --list

# Google Colab (A100 GPU or 24-core EPYC CPU via runplz; select subsets with PARAKEET_BENCHMARKS):
PARAKEET_BENCH_MODE=gpu PARAKEET_BENCHMARKS=array,diverse,nanogpt runplz colab tools/colab_full_bench.py
PARAKEET_BENCH_MODE=cpu PARAKEET_COLAB_TPU=v5e1 runplz colab tools/colab_full_bench.py

# Modal (runs NVIDIA A100 GPU and 32-core CPU in parallel at exact matched shapes):
modal run tools/modal_suite_bench.py --benchmarks array,diverse,nanogpt --out-dir /tmp/parakeet-unified-suite
modal run tools/modal_suite_bench.py --benchmarks bio,scientific --out-dir /tmp/parakeet-scibio

# Real NVIDIA GPU CUDA pytest suite on Modal:
modal run tools/modal_cuda_test.py

# Regenerate all SVG figures from committed raw JSONs:
python tools/gen_benchmark_figures.py
```

### Environments and fairness notes

* **Unified `--scale suite` run (`suite-a100.json` &amp; `suite-cpu32.json`):**
  NVIDIA A100-SXM4 (CUDA 12.6, PyTorch 2.15, JAX 0.12.1, CuPy 14.2, Faiss 1.14,
  PyKeOps 2.3; GPU-resident `float32` / TF32 or `float64` with explicit CUDA
  synchronization, `n = 11` array / `n = 7` diverse / `n = 15` nanoGPT warmed
  replicates) and a 32-core x86_64 Linux worker (`32` threads, `64 GiB` RAM,
  `JAX_PLATFORMS=cpu`, `n = 3` warmed replicates on the multi-second suite
  shapes). Every benchmark arm is verified against a reference implementation
  for exact indices or tight numerical tolerances before timing.
* **32-core CPU &amp; 24-core Colab AMD EPYC 7B13 suites:** `modal-cpu32-*`
  (32 threads, `n = 11` scientific/bio, `n = 9` GBDT trees) and `colab-epyc24-*`
  (24 threads, `pandas 2.2.3`, `salmon 1.10.0`, `minimap2`/`mappy`, `Biotite`,
  `Biopython`, `parasail`, `edlib`, `rapidfuzz`, `RDKit`, `Numba`, `PyTorch`,
  `SciPy`, `NumPy`, `n = 11`).
* **Apples-to-oranges disclosures:** On long-read RNA mapping, Parakeet runs
  in-memory SSHash k-mer pseudoalignment while `minimap2` runs full
  splice-aware alignment. On RNA-seq EM quantification, Parakeet runs in-memory
  over preloaded arrays while `salmon quant` is timed as an end-to-end CLI
  process including disk FASTQ/output I/O. On Isovar RNA-seq assembly, Parakeet
  and Numba run all three stages (read partitioning, greedy overlap assembly
  capped at `max_contigs=8` with monotonic coverage trimming, and codon
  translation), while `openvax/isovar`'s `VariantSequenceCreator` runs
  exhaustive multi-branch overlap assembly over pre-constructed `AlleleRead`
  objects. On logistic regression CPU,
  `scikit-learn` runs quasi-Newton L-BFGS to convergence while all GD arms run
  50 full-batch steps. On the tabular suite, `Parakeet (direct pd.DataFrame)`
  includes per-call Arrow C Data Interface ingest while `pandas (eager)` runs
  single-threaded Cython/NumPy.

### Raw JSON downloads

* **Unified `--scale suite` (matched GPU + CPU shapes, >10 ms fastest GPU):**
  [NVIDIA A100 (`suite-a100.json`)](assets/suite-a100.json) ·
  [NVIDIA A100 scientific &amp; bio (`suite-a100-scibio.json`)](assets/suite-a100-scibio.json) ·
  [32-core CPU (`suite-cpu32.json`)](assets/suite-cpu32.json)
* **Additional A100 runs:**
  [PTX vs. NVRTC vs. nvcc](assets/colab-a100-nanogpt-compilers.json) ·
  [pairwise scaling](assets/colab-a100-pairwise.json) ·
  [earlier large-scale A100](assets/colab-a100-large.json) ·
  [earlier nanoGPT A100](assets/colab-a100-nanogpt.json)
* **32-core CPU suites:**
  [GBDT trees](assets/modal-cpu32-trees.json) ·
  [scientific suite](assets/modal-cpu32-scientific.json) ·
  [bioinformatics suite](assets/modal-cpu32-bio.json) ·
  [Isovar RNA-seq assembly](assets/modal-cpu32-isovar.json) ·
  [array compile reuse](assets/modal-cpu32-release.json)
* **24-core Colab AMD EPYC 7B13:**
  [tabular / pandas suite](assets/colab-epyc24-pandas.json) ·
  [scientific idiomatic styles](assets/colab-epyc24-scientific.json) ·
  [bioinformatics suite](assets/colab-epyc24-bio.json) ·
  [diverse algorithms](assets/colab-epyc24-diverse.json)
* **Apple M1 Pro (10-core CPU):**
  [tabular / pandas suite](assets/pandas-suite-m1pro.json) ·
  [scientific idiomatic styles](assets/scientific-idioms-m1pro.json) ·
  [bioinformatics suite](assets/bio-benchmarks-m1pro.json)

For earlier hardware baselines (NVIDIA L4, A10G, and 1.0.0 comparisons), see
[Earlier hardware baselines](benchmarks-archive.md).
