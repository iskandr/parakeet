---
title: Parakeet
description: Algebraic runtime compiler for data-parallel Python and NumPy — fused native code for multi-core CPUs, Apple Metal, and NVIDIA CUDA.
hide:
  - navigation
  - toc
---

<div class="pk-intro" markdown>
<div class="pk-identity" markdown>

# ![Parakeet](assets/logo.png){ .pk-wordmark width="1746" height="520" }

<p class="pk-lead">Algebraic runtime compiler for numerical Python.</p>

<p class="pk-sub">
Parakeet specializes Python functions at call time into typed, coordinate-indexed
data-parallel operators, simplifies them using inferred algebraic laws, tiles
them across cache, GPU shared memory, and host↔VRAM budgets, and compiles native
code for multi-core CPUs, Apple Metal, and NVIDIA CUDA.
</p>

<div class="pk-actions" markdown>
[Get started](quickstart.md){ .md-button .md-button--primary }
[Guide](language.md){ .md-button }
[Compiler &amp; IR](internals.md){ .md-button }
[Benchmarks](release-benchmarks.md){ .md-button }
</div>

</div>
<div class="pk-example" markdown>

=== "NumPy"

    ```python
    import numpy as np
    import parakeet as par

    @par.jit
    def nearest_neighbor(queries, refs):
      delta = queries[:, None, :] - refs[None, :, :]
      return np.argmin(np.sum(delta**2, axis=2), axis=1)
    ```

    Streams L1/SRAM tiles on CPU, Metal, and CUDA without allocating the
    `N × M` distance matrix, preserving NumPy's exact first-index tie rule.

=== "SciPy"

    ```python
    import scipy.signal as signal
    import scipy.special as special
    import parakeet as par

    @par.jit
    def filter_and_calibrate(x, b, a):
      y = signal.lfilter(b, a, x)
      return special.logsumexp(special.expit(y), axis=-1)
    ```

    Lowers 1st-order `lfilter` to a chunkwise parallel affine scan and fuses
    `expit` and `logsumexp` into one streaming reduction across CPU, Metal,
    and CUDA.

=== "pandas"

    ```python
    import pandas as pd
    import parakeet as par

    @par.jit
    def group_stats(df):
      return df.groupby(["region", "sector"]).agg(
        rev_sum=("rev", "sum"),
        rev_mean=("rev", "mean"),
        rev_std=("rev", "std"),
      )
    ```

    Compiles multi-key integer factorization and fused scatter reductions over
    500k+ rows in one parallel pass over Arrow/NumPy columns (10–19× faster
    than pandas on A100; 3–4× on CPU).

=== "PyTorch"

    ```python
    import torch
    import parakeet as par

    class Block(torch.nn.Module):
      def __init__(self, d):
        super().__init__()
        self.norm = torch.nn.RMSNorm(d)
        self.q = torch.nn.Linear(d, d)

      def forward(self, x):
        h = self.q(self.norm(x))
        return torch.einsum("bd,bd->b", h, x)

    compiled = par.jit(Block(256))  # backend inferred from x.device
    loss = compiled(torch.randn(64, 256)).sum()
    loss.backward()
    ```

    Infers CPU or CUDA directly from the input tensor's device, borrows CUDA
    pointers on PyTorch's active stream, and integrates with `torch.autograd`.

=== "xarray"

    ```python
    import xarray as xr
    import parakeet as par

    @par.jit
    def zonal_anomaly(temp):
      tropics = temp.sel(lat=slice(-30.0, 30.0))
      return tropics - tropics.mean(dim="lon")
    ```

    Resolves dimension names and coordinate slices at compile time, fuses
    labeled reductions and aligned broadcasts into native kernels, and returns
    a standard `xarray.DataArray`.

</div>
</div>

<div class="pk-install" markdown>

```bash
pip install parakeet              # Multi-core CPU (Python 3.11+, NumPy 2, C compiler)
pip install "parakeet[cuda12]"    # + NVIDIA CUDA (NVRTC, Direct PTX, cublasLt, CUDA Graphs)
pip install "parakeet[metal]"     # + Apple Silicon Metal (MSL + simdgroup_matrix)
```

Core `parakeet` depends only on NumPy and a C compiler. Optional library
adapters for PyTorch, pandas, Apache Arrow, SciPy, xarray, and Biotite/ASE/RDKit
activate lazily when those libraries are imported.

</div>

## Compilation model

Parakeet compiles a typed, array-oriented subset of Python through explicit,
verifiable stages ([Compiler pipeline](internals.md)):

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Data-Parallel Surface &amp; Library Adapters</strong> <span class="pk-pill">Front-End</span></div>

Specializes NumPy broadcasting, comprehensions, loops, explicit operators
([`par.map`](api.md#parakeet.map), [`par.reduce`](api.md#parakeet.reduce), [`par.ireduce`](api.md#parakeet.ireduce), [`par.fold`](api.md#parakeet.fold), [`par.scan`](api.md#parakeet.scan), [`par.scatter_reduce`](api.md#parakeet.scatter_reduce),
[`par.wavefront`](api.md#parakeet.wavefront)), compile-time records (`@dataclass`, [`par.nn.Module`](api.md#parakeet.nn.Module)), and
supported subsets of PyTorch, pandas, Arrow, SciPy, and xarray onto plain arrays
and coordinate-indexed operators.

[Language &amp; types](language.md) · [Data-parallel operators](operators.md) · [Library adapters](wrappers.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Algebraic Inference &amp; Fusion</strong> <span class="pk-pill">Algebra</span></div>

Infers [`Fold`](ir-reference.md#parakeet.syntax.ir.Fold), [`Semiring`](ir-reference.md#parakeet.transforms.algebraic_properties.SemiringLaw), and [`Homomorphism`](ir-reference.md#parakeet.transforms.algebraic_properties.HomomorphismLaw) laws per specialization
(`spec.algebra`), runs Generalized Variable Elimination (GVE), contraction
reassociation (MLA absorption), producer-consumer/sibling fusion, and
forward/reverse/higher-order autodiff ([`grad`](api.md#parakeet.grad), [`jvp`](api.md#parakeet.jvp), [`hvp`](api.md#parakeet.hvp)) with algebraic
rematerialization.

[Compiler pipeline](internals.md) · [Five-op IR &amp; tiling](primitives.md) · [Algebraic optimization](algebra.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Tiling, Out-of-Core Chunking &amp; Bufferization</strong> <span class="pk-pill">Memory</span></div>

Decomposes computations across the full memory hierarchy: on-chip cache/SRAM
tiling ([`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile), rescaled-monoid FlashAttention/CCE/RBF, chunkwise scans,
wavefront macro-tiles), default live-VRAM out-of-core chunking on CUDA
(`memory_budget="auto"` via `cuMemGetInfo`), and alias-safe bufferization with
arena packing.

[Backends &amp; VRAM streaming](backends.md) · [Rewrite catalog](rewrites.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Multi-Target Scheduling &amp; Late Vendor BLAS</strong> <span class="pk-pill">Targets</span></div>

Lowers to multi-core CPU (threads / OpenMP / GCD + SIMD), Apple Metal
(`simdgroup_matrix`), or NVIDIA CUDA (NVRTC, Direct PTX `mma.sync`/`cp.async`,
Concurrent CUDA Graph DAGs). Late-matches remaining dense contractions to
`cblas_?gemm` or `cublasLt` only when compiled fusion does not win.

[Performance](performance.md) · [Benchmarks](release-benchmarks.md) · [IR reference](ir-reference.md)
</div>

</div>

## Pipeline overview

<figure markdown="span">
  ![Parakeet compiler visual abstract: shipping pipeline from Python array syntax through direct staged elaboration, opt-in 5-op SSA bridge, algebraic normalization and fusion, explicit tiling/out-of-core chunking/bufferization, to C/OpenMP, Metal, CUDA/PTX, and late vendor BLAS, plus the Wave 6 target architecture](assets/diag-compiler-overview.svg)
  <figcaption><strong>Compiler visual abstract.</strong> See [Compiler pipeline](internals.md) for the stage-by-stage walkthrough and [IR &amp; algebraic graph reference](ir-reference.md) for node definitions.</figcaption>
</figure>

## Where to start

| Goal | Start here |
|---|---|
| Write and profile your first `@par.jit` kernel | [Quickstart](quickstart.md) · [Arrays, types &amp; Python subset](language.md) |
| Use data-parallel operators and autodiff | [Data-parallel operators](operators.md) · [Automatic differentiation](autodiff.md) |
| Use library adapters (PyTorch, pandas, Arrow, SciPy, xarray, bio) | [Library adapters](wrappers.md) · [PyTorch &amp; autograd](pytorch.md) · [Bioinformatics](bioinformatics.md) |
| Inspect IR, algebraic laws, tiling, and measured benchmarks | [Compiler pipeline](internals.md) · [Algebraic optimization](algebra.md) · [Release benchmarks](release-benchmarks.md) |

---

*Origins:* Parakeet grew out of compiler research at NYU's Courant Institute
(USENIX HotPar '12; PhD theses of Eric Hielscher, 2013, and Alex Rubinsteyn,
2014). See [Design, boundaries, and history](philosophy.md#origins-and-research-lineage).
