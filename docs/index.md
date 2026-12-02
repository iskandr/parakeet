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

=== "NumPy Pairwise Search"

    ```python
    import numpy as np
    import parakeet as par

    @par.jit
    def nearest_neighbor(queries, refs):
      delta = queries[:, None, :] - refs[None, :, :]
      return np.argmin(np.sum(delta ** 2, axis=2), axis=1)
    ```

    Streams L1/SRAM tiles on CPU, Metal, and CUDA without allocating the
    `N × M` distance matrix, preserving NumPy's exact first-index tie rule.

=== "PyTorch `nn.Module`"

    ```python
    import torch
    import parakeet as par

    class Block(torch.nn.Module):
      def __init__(self, d):
        super().__init__()
        self.norm = torch.nn.RMSNorm(d)
        self.proj = torch.nn.ModuleDict({"q": torch.nn.Linear(d, d)})

      def forward(self, x):
        h = self.proj["q"](self.norm(x))
        return torch.einsum("bd,bd->b", h, x)

    compiled = par.jit(Block(256).cuda())
    loss = compiled(torch.randn(64, 256, device="cuda")).sum()
    loss.backward()  # zero-copy CUDA tensors + compiled VJP
    ```

    Borrows CUDA pointers directly on PyTorch's active stream and integrates
    with `torch.autograd` and standard PyTorch optimizers.

=== "pandas `DataFrame`"

    ```python
    import pandas as pd
    import parakeet as par

    @par.jit
    def summarize_orders(df, min_qty=2):
      kept = df.query("qty >= @min_qty and region in ('US', 'EU')")
      kept["rev"] = kept.price * kept.qty
      return kept.groupby("region")["rev"].agg(["sum", "mean", "count"])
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

## What Parakeet v1.39+ gives you

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Idiomatic Python, NumPy &amp; PyTorch</strong> <span class="pk-pill">Surface</span></div>

Compile NumPy broadcasting, comprehensions, loops, plain Python classes
(`@dataclass`, `par.nn.Module`), native **`par.jit(torch.nn.Module)`**,
`pandas.DataFrame` (`query`/`eval`/`groupby`/`merge_asof`), Apache Arrow,
SciPy, xarray, and `RaggedArray` — or write explicit operators (`par.map`,
`par.reduce`, `par.fold`, `par.scan`, `par.scatter_reduce`, `par.wavefront`).

[Language &amp; OOP](language.md) · [PyTorch guide](pytorch.md) · [pandas &amp; Arrow](wrappers.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Algebraic Graph Optimization &amp; Tiling</strong> <span class="pk-pill">Algebra</span></div>

Lifts index-space IR into a unified **`AlgebraicGraph`** with symbolic property
inference (`par.inspect_algebraic_properties`), Generalized Variable
Elimination (GVE), cross-statement contraction-marginal and contraction-scan
pushdown, rescaled-monoid FlashAttention / Cut Cross-Entropy tiling, and
chunkwise State-Space Duality (Mamba-2).

[Algebraic optimization](algebra.md) · [Rewrite catalog](rewrites.md) · [Index-space IR](primitives.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Composable Autodiff &amp; Deep-Model Outlining</strong> <span class="pk-pill">Autodiff</span></div>

Reverse (`grad`, `value_and_grad`, `vjp`, `jacrev`), forward (`jvp`, `linearize`,
`jacfwd`), and higher-order (`hvp`, `hessian`) AD emit the same `Index*` IR,
with algebraic rematerialization and `O(√T)` checkpointed loops. Repeated layers
outline automatically into `CallSub`, keeping compile time and IR size **$O(1)$
in model depth**.

[Automatic differentiation](autodiff.md) · [Compiler pipeline](internals.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Multi-Core CPU, Metal &amp; NVIDIA CUDA</strong> <span class="pk-pill">Targets</span></div>

Compiles one Python function to multi-core CPU (BLAS + SIMD + cache tiling),
Apple Metal (`simdgroup_matrix`), or NVIDIA CUDA: zero-header NVRTC, Direct
PTX (`cuda_compiler="ptx"`), `cublasLt` `fp16`/`bf16`, TF32 WMMA, **Concurrent
CUDA Graph DAGs**, and automatic **`vram_budget_bytes` out-of-core streaming**.

[Backends &amp; VRAM streaming](backends.md) · [Performance](performance.md) · [Benchmarks](release-benchmarks.md)
</div>

</div>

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
