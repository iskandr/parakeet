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

## Example: nearest neighbor

```python
import numpy as np
import parakeet as par


@par.jit
def nearest_numpy(queries, references):
  delta = queries[:, None, :] - references[None, :, :]
  d2 = np.sum(delta ** 2, axis=2)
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

## What it looks like

Wrap a short Python function with [`@par.jit`](api.md#parakeet.jit) and call it like normal Python.
Parakeet compiles the types on the first call and runs native code after that.

**Fused array math.** Instead of allocating temporary arrays for `x * a`, `tanh(...)`, and `+ b`, Parakeet fuses the expression into one parallel pass over memory:

```python
@par.jit
def affine_tanh(x, a, b):
  return np.tanh(x * a) + b
```

**Pairwise search without an `N × M` matrix.** Even though this looks like 3D NumPy broadcasting, Parakeet streams tiles through cache or GPU shared memory and keeps only the winning index per query:

```python
@par.jit
def nearest(queries, refs):
  return np.argmin(np.sum((queries[:, None, :] - refs[None, :, :]) ** 2, axis=2), axis=1)
```

**Comprehensions over variable-length sequences.** Filter a [`RaggedArray`](primitives.md#expand) of DNA reads by Phred quality (or extract k-mers with a nested `for`) in parallel with plain Python comprehensions:

```python
@par.jit
def keep_high_q(reads, quals, min_q=25.0):
  return [r for r, q in zip(reads, quals) if np.mean(q) >= min_q]
```

**Automatic differentiation.** [`par.grad`](api.md#parakeet.grad) and [`par.value_and_grad`](api.md#parakeet.value_and_grad) differentiate straight through NumPy ops, loops, and plain Python classes / [`par.nn.Module`](api.md#parakeet.nn.Module) objects:

```python
grad_w = par.grad(lambda w, x, y: np.mean((x @ w - y) ** 2))(w, x, y)
```

**Direct `pandas` DataFrames.** Pass a real `pandas.DataFrame` or `pandas.Series` straight into [`@par.jit`](api.md#parakeet.jit) to run multi-core filtering, joins, rolling windows, and fused grouped aggregations ([`parakeet.pandas`](wrappers.md#4-pandas-parakeetpandas)):

```python
@par.jit
def dept_stats(df):
  return df[df["active"]].groupby("dept")["salary"].agg(["mean", "std", "count"])
```

**Plain Python loops that parallelize automatically.** Linear recurrences like an exponential moving average are rewritten into parallel chunk scans across CPU cores:

```python
@par.jit
def ema(x, alpha=0.1):
  out = np.empty_like(x)
  s = x[0]
  for t in range(len(x)):
    s = (1.0 - alpha) * s + alpha * x[t]
    out[t] = s
  return out
```

**Run the same function on Apple Metal or NVIDIA CUDA.** Move arrays once with [`par.to_device`](api.md#parakeet.to_device) and run the exact same [`@par.jit`](api.md#parakeet.jit) function under [`par.options(backend="cuda")`](api.md#parakeet.options) (or `"metal"`):

```python
x_gpu = par.to_device(x, backend="cuda")  # or "metal" on Apple Silicon
with par.options(backend="cuda"):
  y_gpu = affine_tanh(x_gpu, a_gpu, b_gpu)
```

## What Parakeet gives you

<div class="pk-prim-grid" markdown>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Idiomatic Python &amp; NumPy</strong></div>

Write NumPy expressions, comprehensions, explicit loops, ordinary Python classes
([`par.nn.Module`](api.md#parakeet.nn.Module) / `@dataclass`), `pandas` DataFrames,
or explicit operators ([`par.map`](operators.md#map),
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

[How Parakeet optimizes](primitives.md) · [Algebraic optimization](algebra.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Composable Gradients</strong></div>

[`par.grad`](api.md#parakeet.grad),
[`par.value_and_grad`](api.md#parakeet.value_and_grad),
[`par.jvp`](api.md#parakeet.jvp), [`par.vjp`](api.md#parakeet.vjp), and
[`par.hvp`](api.md#parakeet.hvp) differentiate directly through loops, arrays,
and [`par.nn.Module`](api.md#parakeet.nn.Module) parameters, so forward pass,
backward pass, and optimizer compile into one native step.

[Automatic differentiation](autodiff.md)
</div>

<div class="pk-prim-card" markdown>
<div class="pk-prim-head"><strong>Multi-core CPU, Metal &amp; CUDA</strong></div>

One Python function compiles to sequential C, multi-core threads, OpenMP, GCD,
Apple Metal, or NVIDIA CUDA (with TF32 Tensor Cores). Keep arrays resident on
device across calls with
[`par.to_device`](api.md#parakeet.to_device).

[Backends and GPUs](backends.md) · [Benchmarks](release-benchmarks.md)
</div>

</div>

## Recurring styles

Throughout the docs and [gallery](gallery.md), examples use consistent suffixes
so you can recognize each style at a glance:

* `*_numpy`: NumPy broadcasting and array expressions
* `*_comp`: Python comprehensions
* `*_loop`: explicit Python `for` loops
* `*_par`: explicit Parakeet operators ([`par.map`](operators.md#map),
  [`par.allpairs`](operators.md#allpairs), [`par.fold`](operators.md#fold),
  [`par.imap`](operators.md#imap), [`par.scatter_add`](operators.md#scatter_add),
  [`par.scan`](operators.md#scan))
* `*_helpers`: wrapped [`par.nn`](api.md#parakeet.nn) / [`par.optim`](api.md#parakeet.optim) helpers where applicable
* `*_pandas` / `*_scipy`: tabular [`parakeet.pandas`](wrappers.md#4-pandas-parakeetpandas) and [`parakeet.scipy`](wrappers.md#2-scipy-parakeetscipy) wrappers

For elementwise work like `tanh(x * alpha) + beta`, `_numpy`, `_comp`, and
`_par` compile to the same single-pass parallel loop with zero temporary
arrays; `_loop` compiles to a single sequential C loop:

```python
--8<-- "examples/tanh_rescale.py:tanh_rescale_four_ways"
```

## Origins

Parakeet grew out of compiler research at NYU (Courant Institute), first
presented at USENIX HotPar '12 and formalized in the PhD theses of Eric
Hielscher (2013) and Alex Rubinsteyn (2014). See
[Design, boundaries, and history](philosophy.md#origins-and-research-lineage)
for papers, talks, and lineage.

## Documentation map

| Section | What is inside | Start here |
|---|---|---|
| **[Guide](quickstart.md)** (how to use Parakeet) | Quickstart, Python subset &amp; OOP, operators, autodiff, pandas/Arrow/SciPy wrappers, porting guide, GPUs, tuning, debugging | [Quickstart](quickstart.md) · [Porting code](porting.md) · [Python subset &amp; OOP](language.md) |
| **[Examples](gallery.md)** | Multi-style kernel gallery, nanoGPT training, bioinformatics &amp; structural biology, diverse algorithms | [Kernel gallery](gallery.md) · [Train nanoGPT](gallery/nanogpt.md) · [Bioinformatics](bioinformatics.md) |
| **[Benchmarks](release-benchmarks.md)** | Per-problem GPU vs. CPU benchmarks (NVIDIA A100, 32-core CPU, 24-core EPYC, M1 Pro) and compile-vs-runtime Pareto charts | [Release benchmarks](release-benchmarks.md) |
| **[Compiler](primitives.md)** | 8-operator IR &amp; tiling, algebraic optimizations, rewrite catalog, 12-pass pipeline, design scope | [Operators &amp; tiling](primitives.md) · [Algebraic optimization](algebra.md) · [Compiler pipeline](internals.md) |
| **[Reference](api.md)** | Public API, supported NumPy/SciPy/pandas functions, config options, migration, changelog | [API](api.md) · [Supported functions](supported.md) · [Changelog](changelog.md) |
