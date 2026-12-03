---
title: Parakeet
description: Algebraic runtime compiler for NumPy, PyTorch, and pandas — fused native code for multi-core CPUs, Apple Metal, and NVIDIA CUDA.
hide:
  - navigation
  - toc
---

<div class="pk-intro" markdown>
<div class="pk-identity" markdown>

# ![Parakeet](assets/logo.png){ .pk-wordmark width="1746" height="520" }

<p class="pk-lead">Algebraic runtime compiler for numerical Python.</p>

<p class="pk-sub">
Compile idiomatic NumPy, PyTorch <code>nn.Module</code>s, pandas <code>DataFrame</code>s,
and data-parallel Python into fused, tiled native code for multi-core CPUs,
Apple Metal, and NVIDIA CUDA — with composable autodiff and zero-copy device interop.
</p>

<div class="pk-actions" markdown>
[Get started](quickstart.md){ .md-button .md-button--primary }
[PyTorch guide](pytorch.md){ .md-button }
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

    compiled = par.jit(Block(256).cuda())
    loss = compiled(torch.randn(64, 256, device="cuda")).sum()
    loss.backward()  # zero-copy CUDA + compiled VJP
    ```

    Borrows CUDA pointers directly on PyTorch's active stream and integrates
    with `torch.autograd` and standard PyTorch optimizers.

=== "pandas"

    ```python
    import pandas as pd
    import parakeet as par

    @par.jit
    def summarize_orders(df, min_qty=2):
      kept = df.query("qty >= @min_qty and region == 'US'")
      kept["rev"] = kept.price * kept.qty
      return kept.groupby("region")["rev"].agg(["sum", "mean"])
    ```

    Compiles static `df.query(...)` expressions and multi-channel
    `groupby().agg(...)` into a single parallel native pass over Arrow columns.

</div>
</div>

<div class="pk-install" markdown>

```bash
pip install parakeet              # Multi-core CPU (Python 3.11+, NumPy 2, C compiler)
pip install "parakeet[cuda12]"    # + NVIDIA CUDA (NVRTC, Direct PTX, cublasLt, CUDA Graphs)
pip install "parakeet[metal]"     # + Apple Silicon Metal (MSL + simdgroup_matrix)
```

Core `parakeet` has **zero non-NumPy runtime dependencies**. Optional PyTorch,
pandas, Apache Arrow, SciPy, and xarray adapters activate automatically when
those libraries are imported.

</div>

## What Parakeet gives you

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Arrays, NumPy &amp; Python Libraries</strong> <span class="pk-pill">Surface</span></div>

Compile NumPy arrays, broadcasting, comprehensions, loops, compile-time structs
(`@dataclass`, `par.nn.Module`), **`par.jit(torch.nn.Module)`**,
`pandas.DataFrame` (`query`/`eval`/`groupby`/`merge_asof`), Apache Arrow,
SciPy, xarray, and `RaggedArray` — or write explicit operators (`par.map`,
`par.reduce`, `par.ireduce`, `par.fold`, `par.scan`, `par.scatter_reduce`,
`par.wavefront`).

[Arrays &amp; types](language.md) · [PyTorch guide](pytorch.md) · [pandas &amp; Arrow](wrappers.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Algebraic Graph &amp; Operator IR</strong> <span class="pk-pill">Algebra</span></div>

Elaborates array expressions directly into coordinate-driven `Index*` IR (with
an opt-in 5-op value-level SSA bridge in `parakeet/ssa/`), infers `Fold` /
`Semiring` / `Homomorphism` laws per specialization (`spec.algebra`), and runs
GVE, contraction pushdown, rescaled-monoid tiling (FlashAttention, CCE, RBF),
and chunkwise State-Space Duality.

[Compiler architecture](internals.md) · [Five-op SSA &amp; Index IR](primitives.md) · [Algebraic optimization](algebra.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Composable Autodiff &amp; Deep-Model Outlining</strong> <span class="pk-pill">Autodiff</span></div>

Reverse (`grad`, `value_and_grad`, `vjp`, `jacrev`), forward (`jvp`, `linearize`,
`jacfwd`), and higher-order (`hvp`, `hessian`) AD emit the same `Index*` IR
with algebraic rematerialization and `O(√T)` checkpointed loops. Repeated
layers outline into `CallSub` for **$O(1)$ compile time in depth**.

[Automatic differentiation](autodiff.md) · [Rewrite catalog](rewrites.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Multi-Core CPU, Metal &amp; NVIDIA CUDA</strong> <span class="pk-pill">Targets</span></div>

Compiles one Python function to multi-core CPU (OpenMP / threads + SIMD +
cache tiling), Apple Metal (`simdgroup_matrix`), or NVIDIA CUDA (NVRTC, Direct
PTX, `mma.sync`, **Concurrent CUDA Graph DAGs**, and `vram_budget_bytes`
streaming), with late-matched `cblas_?gemm` / `cublasLt` used unless compiled
fusion wins.

[Backends &amp; VRAM streaming](backends.md) · [Performance](performance.md) · [Benchmarks](release-benchmarks.md)
</div>

</div>

## How Parakeet compiles a program

Every NumPy expression, comprehension, `par.*` call, PyTorch module, and pandas
pipeline elaborates directly into coordinate-driven `Index*` operators — with
no separate middle-end indexification pass — before algebraic optimization,
monoidal/cache tiling, loop lowering, and target codegen (with an opt-in 5-op
value-level SSA bridge in `parakeet/ssa/`):

<figure markdown="span">
  ![Parakeet compiler visual abstract: today's shipping pipeline from Python array syntax through direct staged elaboration and autodiff, opt-in 5-op SSA bridge, Index* algebraic optimization and tiling, to C/OpenMP, Metal, CUDA/PTX, and optional vendor BLAS, plus the in-progress Wave 6 target architecture](assets/diag-compiler-overview.svg)
  <figcaption><strong>Compiler visual abstract.</strong> See [Compiler pipeline](internals.md), [Five-op SSA IR &amp; tiling](primitives.md), and the [IR &amp; algebraic graph reference](ir-reference.md) for the full walkthrough.</figcaption>
</figure>

## Choose your starting point

| If you are coming from... | What works out of the box | Start here |
|---|---|---|
| **NumPy / SciPy / Numba** | Broadcast fusion, tiled pairwise search, multi-core CPU & GPU with `@par.jit` | [Quickstart](quickstart.md) · [Porting guide](porting.md) |
| **PyTorch training & inference** | `par.jit(model)` with zero-copy CUDA tensors, autograd VJP, `par.torch_op`, `RMSNorm`, `ModuleDict`, `einsum` | [PyTorch &amp; autograd](pytorch.md) · [Train nanoGPT](gallery/nanogpt.md) |
| **pandas, Arrow & bioinformatics** | Native `DataFrame.query`/`groupby`/`merge_asof`, Arrow PyCapsules, `RaggedArray`, `Alphabet`, `BitPackedArray` | [pandas, Arrow &amp; SciPy](wrappers.md) · [Bioinformatics](bioinformatics.md) |
| **Compiler internals & benchmarks** | `AlgebraicGraph`, `Index*` IR, GVE, monoidal tiling, CUDA Graph DAGs, A100 & 32-core CPU benchmarks | [Compiler pipeline](internals.md) · [Algebraic optimization](algebra.md) · [Release benchmarks](release-benchmarks.md) |

---

*Origins:* Parakeet grew out of compiler research at NYU's Courant Institute
(USENIX HotPar '12; PhD theses of Eric Hielscher, 2013, and Alex Rubinsteyn,
2014). See [Design, boundaries, and history](philosophy.md#origins-and-research-lineage).
