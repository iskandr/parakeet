---
title: Parakeet
description: Compile numerical Python and NumPy into fused native code for multi-core CPUs, Apple Metal, and NVIDIA CUDA.
hide:
  - navigation
  - toc
---

<div class="pk-intro" markdown>
<div class="pk-identity" markdown>

# ![Parakeet](assets/logo.png){ .pk-wordmark width="1746" height="520" }

<p class="pk-lead">A data-parallel compiler for numerical Python.</p>

Write ordinary NumPy, Python comprehensions, loops, or explicit data-parallel
operators ([`par.map`](operators.md#map), [`par.reduce`](operators.md#reduce),
[`par.fold`](operators.md#fold), [`par.scan`](operators.md#scan),
[`par.allpairs`](operators.md#allpairs)). On the first call, Parakeet
[specializes](internals.md#1-specialization) your function for its input types
and ranks, [fuses and tiles](algebra.md) the array math algebraically, and
compiles native code for multi-core CPUs, Apple Metal, and NVIDIA CUDA.

[Get started](quickstart.md){ .md-button .md-button--primary }
[Explore the gallery](gallery.md){ .md-button }

</div>
<div class="pk-example" markdown>

## Exact nearest neighbor

```python
import numpy as np
import parakeet as par


@par.jit
def nearest_numpy(queries, references):
  delta = queries[:, None, :] - references[None, :, :]
  d2 = np.sum(delta ** np.float32(2), axis=2)
  return np.argmin(d2, axis=1)
```

Parakeet streams distances a tile at a time on both CPU and GPU, keeping only
the winning index per tile rather than allocating the `N × M` distance matrix.
Ties preserve NumPy's exact first-index rule.

[Compare timings, scaling, and memory](release-benchmarks.md#overview)

</div>
</div>

## Install

```bash
python -m pip install parakeet
```

Requires Python 3.11+, NumPy 2, and a system C compiler. For GPU backends,
install `parakeet[metal]` on Apple Silicon or `parakeet[cuda12]` with an NVIDIA
GPU. This documentation site tracks the latest `master` branch automatically;
to install unreleased features directly from GitHub, run
`python -m pip install git+https://github.com/iskandr/parakeet.git`.

## What Parakeet gives you

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Idiomatic Python &amp; NumPy</strong></div>

Write NumPy expressions, comprehensions, explicit loops, Pythonic
[`par.nn.Module`](language.md#objects-parnnmodule-and-records) / `@dataclass`
objects, or explicit operators ([`par.map`](operators.md#map),
[`par.fold`](operators.md#fold), [`par.scan`](operators.md#scan),
[`par.scatter_add`](operators.md#scatter_add),
[`par.wavefront`](operators.md#wavefront)). Unsupported constructs fail loudly
with your exact source line.

[Compiled language](language.md) · [Operators](operators.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Automatic Fusion &amp; Tiling</strong></div>

Chained array expressions, boolean filters, same-key histograms, matrix
products, pairwise distances, and online softmax attention fuse and tile into
cache or GPU shared memory without materializing giant intermediates.

[How Parakeet optimizes](primitives.md) · [Algebraic laws](algebra.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Composable Gradients</strong></div>

`par.grad`, `par.value_and_grad`, `par.jvp`, `par.vjp`, and `par.hvp`
differentiate directly through loops, arrays, and `par.nn.Module` parameters,
so forward pass, backward pass, and optimizer compile into one native step.

[Automatic differentiation](autodiff.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Multi-core CPU, Metal &amp; CUDA</strong></div>

One Python function compiles to sequential C, multi-core threads, OpenMP, GCD,
Apple Metal, or NVIDIA CUDA (with TF32 Tensor Cores). Keep arrays resident on
device across calls with
[`par.to_device`](backends.md#device-residency-and-data-movement).

[Backends and GPUs](backends.md) · [Benchmarks](release-benchmarks.md)
</div>

</div>

## Recurring styles

Throughout the docs and [gallery](gallery.md), examples use consistent suffixes
so you can recognize each style at a glance:

* `*_numpy`: NumPy broadcasting and array expressions
* `*_comp`: Python comprehensions
* `*_loop`: explicit Python `for` loops
* `*_par`: explicit Parakeet operators (`par.map`, `par.allpairs`, `par.fold`,
  `par.imap`, `par.scatter_add`, `par.scan`)
* `*_helpers`: wrapped `par.nn` / `par.optim` helpers where applicable
* `*_pandas` / `*_scipy`: tabular [`parakeet.pandas`](wrappers.md#4-pandas-parakeetpandas) and [`parakeet.scipy`](wrappers.md#2-scipy-parakeetscipy) wrappers

For elementwise work like `tanh(x * alpha) + beta`, `_numpy`, `_comp`, and
`_par` compile to the same single-pass parallel loop with zero temporary
arrays; `_loop` compiles to a single sequential C loop:

```python
--8<-- "examples/tanh_rescale.py:tanh_rescale_four_ways"
```

## Origins & research lineage

Parakeet grew out of compiler research at New York University (Courant
Institute). It was first presented in a 2012 workshop paper on parallel
computing
([*Parakeet: A Just-In-Time Parallel Accelerator for Python*](https://www.usenix.org/conference/hotpar12/workshop-program/presentation/rubinsteyn),
USENIX Workshop on Hot Topics in Parallelism / HotPar '12) and in early
[PyData Boston '13](https://vimeo.com/73895275) and
[PyData NYC '13](https://vimeo.com/79556629) talks, then formalized in two NYU
PhD theses:
[Eric Hielscher (2013)](https://cs.nyu.edu/media/publications/eric_h.pdf) on
locality optimization and tiling over data-parallel operator trees, and
[Alex Rubinsteyn (2014)](https://cs.nyu.edu/media/publications/rubinsteyn_alex.pdf)
on runtime type specialization and algebraic fusion. Its central thesis is still
the same: **keep array code in algebraic operator form until the very last
lowering step**, so fusion, cache/GPU tiling, and automatic differentiation are
simple algebraic rewrites instead of fragile C-loop analyses. See
[Design, boundaries, and history](philosophy.md#origins-and-research-lineage).

## Where to go next

* **New to Parakeet?** Follow [Getting started](quickstart.md): five minutes
  from `pip install` to your first compiled function and gradient.
* **Learn by example:** Browse the [Kernel gallery](gallery.md),
  [Train nanoGPT](gallery/nanogpt.md), or
  [Bioinformatics & structural biology](bioinformatics.md).
* **Under the hood:** See [Operators & compilation walkthrough](primitives.md)
  and [Compiler architecture](internals.md) for how Parakeet fuses, tiles, and
  lowers your code.
