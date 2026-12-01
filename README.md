Parakeet
====

[![CI](https://github.com/iskandr/parakeet/actions/workflows/ci.yml/badge.svg)](https://github.com/iskandr/parakeet/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-Parakeet-blue)](https://rubinsteyn.com/parakeet/)

Parakeet is a runtime compiler for an array-oriented subset of Python. It
generates a native specialization of a function for each distinct set of input
types, fuses and tiles array operations algebraically before lowering them to
loops, and runs those loops across CPU cores or on Apple Metal and NVIDIA CUDA
GPUs.

The compiler started as a research project at New York University, first
presented in a 2012 paper at the USENIX Workshop on Hot Topics in Parallelism
([*Parakeet: A Just-In-Time Parallel Accelerator for Python*](https://www.usenix.org/conference/hotpar12/workshop-program/presentation/rubinsteyn),
HotPar '12) and in [PyData '13 talks](https://vimeo.com/73895275), and later
formalized in the NYU PhD theses of
[Eric Hielscher (2013)](https://cs.nyu.edu/media/publications/eric_h.pdf) and
[Alex Rubinsteyn (2014)](https://cs.nyu.edu/media/publications/rubinsteyn_alex.pdf).

Underneath, ordinary NumPy expressions, comprehensions, explicit loops, and
Parakeet's data-parallel operators ([`parakeet.map`](https://rubinsteyn.com/parakeet/operators/#map),
[`imap`](https://rubinsteyn.com/parakeet/operators/#imap),
[`ireduce`](https://rubinsteyn.com/parakeet/operators/#ireduce),
[`reduce`](https://rubinsteyn.com/parakeet/operators/#reduce),
[`fold`](https://rubinsteyn.com/parakeet/operators/#fold),
[`scan`](https://rubinsteyn.com/parakeet/operators/#scan),
[`filter`](https://rubinsteyn.com/parakeet/operators/#filter),
[`scatter_add`](https://rubinsteyn.com/parakeet/operators/#scatter_add),
[`allpairs`](https://rubinsteyn.com/parakeet/operators/#allpairs),
[`flatmap`](https://rubinsteyn.com/parakeet/operators/#flatmap),
[`wavefront`](https://rubinsteyn.com/parakeet/operators/#wavefront))
all lower to the same seven index-space primitives (plus optimizer-emitted
`IndexTile`). Keeping that algebraic structure alive until code generation lets
fusion, cache/GPU tiling, and reverse-mode differentiation (`parakeet.grad`) all
run on one IR.

Parakeet is not a general-purpose compiler for all of Python. It compiles the
numerical subset and reports a source-located compile error whenever you step
outside it.


Example
=======

Wrap a function with **`@parakeet.jit`**, or call data-parallel operators like
`parakeet.map` and `parakeet.imap` directly from Python (their callable
arguments are JIT-compiled automatically). Throughout the docs and examples,
four recurring styles (`_numpy`, `_comp`, `_loop`, `_par`) show how different
Python idioms compile:

```python
import numpy as np
import parakeet as par


@par.jit
def tanh_rescale_numpy(x, alpha=0.5, beta=0.3):
  return np.tanh(x * alpha) + beta


@par.jit
def tanh_rescale_comp(x, alpha=0.5, beta=0.3):
  return np.array([np.tanh(xi * alpha) + beta for xi in x])


@par.jit
def tanh_rescale_loop(x, alpha=0.5, beta=0.3):
  y = np.empty_like(x)
  for i in range(len(x)):
    y[i] = np.tanh(x[i] * alpha) + beta
  return y


@par.jit
def tanh_rescale_par(x, alpha=0.5, beta=0.3):
  return par.map(lambda xi: np.tanh(xi * alpha) + beta, x)


x = np.array([1.0, 2.0, 3.0])
expected = np.tanh(x * 0.5) + 0.3
for fn in (tanh_rescale_numpy, tanh_rescale_comp, tanh_rescale_loop, tanh_rescale_par):
  assert np.allclose(fn(x), expected)
```

`_numpy`, `_comp`, and `_par` compile to the exact same single-pass parallel
loop with zero temporary arrays; `_loop` compiles to a single sequential C loop.


Install
=======

Parakeet requires Python 3.11 or later and a C compiler.

```bash
pip install parakeet                 # CPU backends
pip install "parakeet[metal]"        # + Apple GPUs
pip install "parakeet[cuda12]"       # + NVIDIA GPUs
```


Dependencies
============

Parakeet is written for Python 3.11+ and depends on:

* [NumPy](https://numpy.org) 2.0 or newer
* a C compiler: `clang` from the Xcode command line tools on macOS, `gcc` or
  `clang` on Linux, MinGW-w64 or LLVM on Windows

That's the whole list. If Parakeet can't find a compiler it says so and tells
you how to get one.

For Apple Metal you need a Mac and the
[PyObjC Metal bindings](https://pypi.org/project/pyobjc-framework-Metal/). For
NVIDIA CUDA you need an NVIDIA GPU and [CuPy](https://cupy.dev).


How does it work?
=================

Your untyped function acts as a template from which Parakeet generates one
*type specialization* for each distinct combination of argument dtypes, array
ranks, layouts, and container structure.

During elaboration, helper calls are inlined, closures and tuples disappear,
and array expressions stay *delayed* until something consumes them, so
`np.tanh(x * alpha) + beta` becomes a single loop with no temporary arrays.
What comes out is a small core operator IR (`IndexMap`, `IndexReduce`,
`IndexScan`, `IndexFilter`, `IndexExpand`, `IndexScatter`, `IndexWavefront`,
and `IndexTile`). Middle-end passes apply algebraic rewrites (vertical and
sibling fusion, filter fusion, contraction reassociation, rescaled-monoid and
pairwise fold tiling, chunkwise scans, and cache/GPU blocking) before lowering
to loops, emitting C (plus Metal or CUDA kernels for eligible parallel loops),
compiling with your system C compiler, and caching the result on disk.

Every stage is inspectable:

* `par.typed_repr(f, [x])` prints the typed IR,
* `par.show_rewrite(f, x)` summarizes which algebraic laws fired, and
* `f.specialize(x).source` prints the generated C, Metal, or CUDA source.


Supported language features
===========================

Parakeet compiles a static-type numerical subset of Python:

* Scalar arithmetic, bitwise, and comparison operations (`math`, `uint8`–`uint64`, `int8`–`int64`, `float32`, `float64`, `complex64`, `complex128`, `bool`, `bfloat16` conversions, `popcount`/`clz`/`ctz`)
* Control flow (`if`/`elif`/`else`, `for`, `while`, `for`/`while ... else`, `break`, `continue`, early `return`, scalar `match`/`case`)
* Nested functions, lambdas, and closures; default, keyword, and `*args`/`**kwargs` arguments
* Nested tuples, `NamedTuple`s, fixed string-key dicts, `@dataclass`es, `par.nn.Module` (normal `__init__`, pure methods, `@property`, `__call__`), `par.nn` & `par.optim` helpers, `par.Alphabet` / `par.Vocab` ASCII categorical LUTs, `RaggedArray`, `SortedIndex`, `FrozenHashTable`, and `BlockMask`
* Slices, `range`, `zip`, `enumerate`, `itertools`
* NumPy array expressions (`x[1:, :] + 2 * y[:-1, ::2]`), with broadcasting, boolean masks, integer-array indexing, and in-place updates
* Over 210 NumPy functions, ufuncs, and methods (`np.ones`, `np.sin`, `x.sum(axis=0)`, `np.einsum`, `np.bincount`, `np.sort`, `np.argsort`, `np.searchsorted`, `np.linalg`, `np.random`, and the usual builtins: see the [full list](https://rubinsteyn.com/parakeet/supported/))
* Explicit data-parallel operators (`par.map`, `par.imap`, `par.ireduce`, `par.reduce`, `par.fold`, `par.scan`, `par.filter`, `par.filter_reduce`, `par.flatmap`, `par.filter_pairs`, `par.allpairs`, `par.outer_map`, `par.parfor`, `par.scatter_add`, `par.wavefront`, `par.batched_wavefront`, `par.soft_align`)
* Composable reverse-mode, forward-mode, and higher-order automatic differentiation (`par.grad`, `par.value_and_grad`, `par.jvp`, `par.vjp`, `par.linearize`, `par.linear_transpose`, `par.hvp`, `par.jacfwd`, `par.jacrev`, `par.hessian`, `par.stop_gradient`, `@par.checkpoint`, `@par.custom_vjp`, `@par.custom_jvp`) with checkpointed `for`/`while` loops and algebraic rematerialization for attention, cross-entropy, norms, and soft sequence alignment

Unsupported constructs fail loudly at compile time with the exact source line:

```text
parakeet.errors.UnsupportedError: numpy.fft.fft is not supported in compiled code
  File "demo.py", line 7, in spectrum
    return np.fft.fft(x)
           ^^^^^^^^^^^^^
```

Runtime failures raise the exception NumPy would have raised (`IndexError`,
`ValueError`, `ZeroDivisionError`) instead of crashing the interpreter, even
from inside a parallel loop or GPU kernel.


Backends
========

Parakeet compiles to sequential C, multi-core C, Metal, or CUDA. Switch
backends with `parakeet.config.backend`:

* `"auto"`: the best multi-core strategy available on your machine (default)
* `"c"`: lowers all parallel operators to sequential loops
* `"threads"` / `"multicore"`: runs parallel operators on Parakeet's own thread pool
* `"openmp"`: multi-core via OpenMP
* `"gcd"`: multi-core via Grand Central Dispatch (macOS)
* `"metal"` (or `"mps"`): runs eligible parallel operations on an Apple GPU
* `"cuda"`: runs eligible parallel operations on an NVIDIA GPU
* `"python"`: runs your original function uncompiled, handy for checking whether a bug is in your code or the compiler

You can also pick a backend per function (`@par.jit(backend="metal")`), per call
(`f(x, _backend="c")`), or for a block (`with par.options(backend="c"): ...`).
`par.available_backends()` reports which backends work on your machine and what
is missing for any that don't.

Apple GPUs support `float32`. Requesting Metal for a loop that uses `float64`
raises `BackendUnavailable` at compile time. To run unsupported loops on the
CPU with a warning, use `with par.options(device_fallback="warn"): ...`.


Benchmarks
==========

Parakeet is strongest where NumPy or CuPy allocates large intermediates
(pairwise distances, attention scores, chained elementwise expressions) or where
Python loops replace vectorization. Hand-tuned libraries (`Faiss`, `cuDNN SDPA`,
`cuBLAS`, `XGBoost`, `LightGBM`) and LLVM/XLA compilers (`Numba`, `JAX`,
`torch.compile`) still lead on many workloads; every benchmark reports both
where Parakeet leads and where other tools are faster.

![Large-scale exact 1-NN search latency on NVIDIA A100](docs/assets/bench-1nn-large-a100.svg)

### Summary (NVIDIA A100-SXM4-40GB, 32-core CPU, & 24-core Colab EPYC)

Warmed medians from committed raw JSON files
([`colab-a100-large.json`](docs/assets/colab-a100-large.json),
[`colab-a100-nanogpt.json`](docs/assets/colab-a100-nanogpt.json),
[`modal-cpu32-release.json`](docs/assets/modal-cpu32-release.json),
[`modal-cpu32-scientific.json`](docs/assets/modal-cpu32-scientific.json),
[`modal-cpu32-bio.json`](docs/assets/modal-cpu32-bio.json),
[`colab-epyc24-pandas.json`](docs/assets/colab-epyc24-pandas.json)); fastest
valid time per row is in bold:

| Workload | Fastest baseline | Parakeet (best style) | Notes |
|---|---:|---:|---|
| Exact 1-NN, A100 (`16,384 × 65,536 × 32`) | **`torch.compile(cdist)` 6.73 ms** / Faiss `8.16 ms` | 13.90 ms | Parakeet beats PyKeOps (`17.6`), `torch.compile(bcast)` (`33.0`), JAX (`64.9`); CuPy OOMs (`137 GB`) |
| Gaussian RBF, A100 (`16,384 × 65,536 × 32`) | **PyKeOps 21.79 ms** | 28.85 ms | Parakeet beats `torch.compile(bcast)` (`42.6`), PyTorch `cdist` (`46.3`), JAX (`73.5`); CuPy OOMs |
| Causal attention, A100 (`4 × 16 × 4,096 × 64`) | **PyTorch SDPA 6.59 ms** / JAX `14.89 ms` | 23.54 ms | Parakeet skips `8.6 GB` score buffer and beats CuPy (`63.0 ms`), behind cuDNN SDPA & JAX |
| nanoGPT step, A100 (`L=2` / `L=4`, TF32) | **JAX `jit` 1.72 / 6.05 ms** / `torch.compile` `3.68 / 6.16 ms` | 5.03 / 13.93 ms | Zero cuBLAS; faster than PyTorch eager (`9.30 / 17.82 ms`), slower than JAX & `torch.compile` |
| Gaussian RBF, 32-core CPU (`1,024 × 4,096 × 32`) | Numba parallel `3.96 ms` / PyKeOps `4.23 ms` | **2.93 ms** | Parakeet leads all comparators (SciPy `71.9`, NumPy `261.5 ms`) |
| Scientific suite, 32-core CPU (6 kernels) | **Numba leads 4/6** (BS `3.50`, N-body `2.18`, Jacobi `2.14`, K-means `10.69 ms`) | **Parakeet leads 2/6** (Mandelbrot **4.33**, EMA **17.66 ms**) | Parakeet compiles 1.6-6.0× faster than Numba and runs 10-350× faster than NumPy |
| Bioinformatics, 32-core CPU (6 kernels) | **Numba leads 4/6** (Myers `0.273`, Gotoh `0.762`, Tanimoto `2.37`, pileup `9.53 ms`) | **Kabsch 1.33 ms**, RNA pseudoalign **1.64 ms** | Faster than `rapidfuzz`, `edlib`, `parasail`, `RDKit`, `Biotite`, and PyTorch SVD |
| Tabular / pandas, 24-core Colab EPYC | Eager pandas: GroupBy `15.9`, Join `15.3`, Time-series `45.6 ms` | **GroupBy 2.05 / 7.97**, **Join 9.17**, **TS 3.32 ms** | Dense (`2.05 ms`) & dynamic (`7.97 ms`) GroupBy; 13.7× faster on rolling + EWM time series |

See the full [**Benchmarks report**](https://rubinsteyn.com/parakeet/release-benchmarks/)
for all single-panel charts, cold compile-time comparisons, CUDA backend
comparisons (`nvrtc` vs. `nvcc -O3` vs. direct PTX), and raw JSON downloads,
and see the [**Performance guide**](https://rubinsteyn.com/parakeet/performance/)
for local CPU micro-benchmarks and tuning tips.


More information
================

* Read the [documentation](https://rubinsteyn.com/parakeet/)
* Start with [Getting started](https://rubinsteyn.com/parakeet/quickstart/), the [Kernel gallery](https://rubinsteyn.com/parakeet/gallery/), and [Bioinformatics & structural biology](https://rubinsteyn.com/parakeet/bioinformatics/)
* Explore the [Algebraic laws](https://rubinsteyn.com/parakeet/algebra/) and [Benchmarks](https://rubinsteyn.com/parakeet/release-benchmarks/)
* Coming from Parakeet 0.x? Read the [migration notes](https://rubinsteyn.com/parakeet/migrating/)


History
=======

Parakeet began as an OCaml compiler modeling the array language Q, shifted to
modeling Python, and was reimplemented in Python at New York University
(Courant Institute) by co-creators [Alex Rubinsteyn](https://rubinsteyn.com/)
([`@iskandr`](https://github.com/iskandr)) and
[Eric Hielscher](https://github.com/hielscher)
([`@hielscher`](https://github.com/hielscher)), with
[Nathaniel Weinman](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-257.html),
advised by [Dennis Shasha](https://cs.nyu.edu/~shasha/), and with early advice
from [Russell Power](https://rjp.io/) ([`@rjpower`](https://github.com/rjpower)).
That Python 2 / NumPy 1 compiler lowered numerical Python to a typed SSA IR of
data-parallel adverbs (`Map`, `Reduce`, `Scan`, `OuterMap`, `Filter`), fusing
and tiling algebraically before emitting C, OpenMP, or CUDA.

The original research is documented in:

* **Paper & talks:** [Alex Rubinsteyn](https://rubinsteyn.com/),
  [Eric Hielscher](https://github.com/hielscher),
  [Nathaniel Weinman](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-257.html),
  and [Dennis Shasha](https://cs.nyu.edu/~shasha/),
  [*Parakeet: A Just-In-Time Parallel Accelerator for Python*](https://www.usenix.org/conference/hotpar12/workshop-program/presentation/rubinsteyn)
  (USENIX Workshop on Hot Topics in Parallelism, HotPar '12), plus the [PyData Boston 2013](https://vimeo.com/73895275)
  and [PyData NYC 2013](https://vimeo.com/79556629) talks.
* **PhD thesis (Locality & Tiling):** [Eric Hielscher](https://github.com/hielscher),
  [*Locality Optimization for Data Parallel Programs*](https://cs.nyu.edu/media/publications/eric_h.pdf)
  (NYU, 2013; also [NYU TR2013-955](https://cs.nyu.edu/media/publications/TR2013-955.pdf) /
  [arXiv:1304.1835](https://arxiv.org/abs/1304.1835) with
  [Alex Rubinsteyn](https://rubinsteyn.com/) and
  [Dennis Shasha](https://cs.nyu.edu/~shasha/)):
  `TiledMap`, `TiledReduce`, and `TiledScan` for unified cache tiling, register
  blocking, and loop interchange over adverb trees.
* **PhD thesis (Runtime Compilation & Fusion):** [Alex Rubinsteyn](https://rubinsteyn.com/),
  [*Runtime Compilation of Array-Oriented Python Programs*](https://cs.nyu.edu/media/publications/rubinsteyn_alex.pdf)
  (NYU, 2014): runtime type and value specialization, typed adverb
  IR, algebraic vertical/nested/horizontal fusion, and multi-core/CUDA code
  generation.

Parakeet 1.x is a rewrite for Python 3.11+ and NumPy 2 that keeps `@jit` NumPy
and explicit data-parallel operators together, adds scatter reductions,
multi-state folds, ragged compaction, wavefront DP, chunkwise scans,
rescaled-monoid GPU tiling, and composable AD, and targets multi-core CPUs,
Apple Metal, and NVIDIA CUDA. The older Python 2 codebase remains in Git
history.

BSD 3-clause licensed; see [LICENSE](LICENSE).
