# Design, boundaries, and history

After the [compiler pipeline](internals.md) and [IR overview](primitives.md),
this page explains the tradeoffs and explicit boundaries behind those choices.

## Design rationale & tradeoffs

Numerical Python sits between two worlds. **NumPy** gives concise code and fast
kernels for individual calls, but composing expressions allocates temporary
arrays and sweeps DRAM on every step, and anything outside built-in ufuncs falls
back to slow CPython loops. **C/CUDA compilers** emit fast scalar loops, but
once array expressions are flattened into imperative `for` loops, high-level
mathematical structure (independence, associativity, distributivity, reuse) is
lost and must be painfully recovered by dependence analysis.

Parakeet bridges that gap with one guiding idea: **keep array programs in
algebraic operator form (`Index*` primitives + `AlgebraicGraph`) all the way
through optimization and differentiation.**

1. **Specialize on types, layouts, and shape buckets at call time.** Python
   functions act as templates specialized on argument dtypes, array ranks,
   layouts, and container schemas. Static parameters (`axis=`, tuple length,
   size-1 broadcast axes) specialize automatically, while finite power-of-2
   shape buckets let aligned dimensions share one branchless tiled binary.
2. **Elaborate directly into coordinate-driven operators.** NumPy expressions,
   comprehensions, PyTorch `nn.Module`s, pandas `DataFrame`s, and `par.*` calls
   all elaborate directly into coordinate-driven operators — the 5-op
   value-level SSA core (`Map`, `Reduce`, `Recur`, `Expand`, `Scatter`) and
   bufferized `Index*` primitives — collapsing broadcasts, transposes, and
   slices into plain index arithmetic with no separate middle-end
   indexification pass.
3. **Reason algebraically via `AlgebraicGraph` before lowering.** Symbolic
   property inference, Generalized Variable Elimination (GVE), cross-statement
   contraction-marginal / contraction-scan pushdown, classical fusion, rescaled
   monoidal tiling (FlashAttention, Cut Cross-Entropy, RBF), and chunkwise
   State-Space Duality all operate on the operator IR with explicit soundness
   guards.
4. **Scale to deep models and real GPU hierarchies.** Repeated homogeneous
   blocks outline into `CallSub` for $O(1)$ compile time in depth; CUDA combines
   NVRTC, Direct PTX (`cuda_compiler="ptx"`), `cublasLt` (`fp16`/`bf16`/FP32),
   TF32 WMMA, **Concurrent CUDA Graph DAGs**, and automatic
   `vram_budget_bytes` out-of-core streaming.
5. **Inspectable, fail-loud compilation.** Unsupported constructs raise a
   source-located `CompileError` instead of silently falling back; every pass
   is verified by `par.verify` and inspectable via
   `par.inspect_algebraic_properties`, `par.show_rewrite`,
   `par.estimate_memory_footprint`, `f.specialize()`, and
   `par.find_broken_transform`.

---

## Origins {#origins-and-research-lineage}

Parakeet grew out of research at NYU's Courant Institute by
[Alex Rubinsteyn](https://rubinsteyn.com/) (`@iskandr`) and
[Eric Hielscher](https://github.com/hielscher) (`@hielscher`), with
[Nathaniel Weinman](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2022/EECS-2022-257.html),
advised by [Dennis Shasha](https://cs.nyu.edu/~shasha/) (with early advice from
[Russell Power](https://rjp.io/)). The original idea of compiling
array-oriented Python via runtime specialization, high-level data-parallel
adverbs, algebraic fusion, and operator-level locality tiling was presented at
[USENIX HotPar '12](https://www.usenix.org/conference/hotpar12/workshop-program/presentation/rubinsteyn),
in [PyData '13](https://vimeo.com/73895275) talks, and in the NYU PhD theses of
[Eric Hielscher (2013)](https://cs.nyu.edu/media/publications/eric_h.pdf) and
[Alex Rubinsteyn (2014)](https://cs.nyu.edu/media/publications/rubinsteyn_alex.pdf).

Parakeet 1.x is a ground-up rewrite for Python 3.11+ and NumPy 2 that keeps
that high-level operator-IR architecture while adding strict alias and bounds
checking, `AlgebraicGraph` property inference and GVE, composable automatic
differentiation, Apple Metal and NVIDIA CUDA backends (with `cublasLt`, Direct
PTX, and Concurrent CUDA Graph DAGs), native PyTorch/pandas/Arrow interop, and
bounded-VRAM algebraic streaming.

---

## Current boundaries {#current-boundaries}

Canonical feature tables live on their dedicated pages so they stay in sync
with the codebase:

* **Arrays, types & Python subset:** see [Arrays, types & Python subset](language.md).
* **Python library adapters (`numpy`, `scipy`, `arrow`, `pandas`, `torch`, `xarray`):**
  thin adapters map each library's array, tensor, and tabular operations onto
  Parakeet's core array operators — see [PyTorch & autograd](pytorch.md),
  [pandas, Arrow & SciPy](wrappers.md), and the auto-generated
  [Supported functions](supported.md) reference.
* **Automatic differentiation:** reverse (`grad`, `vjp`, `jacrev`), forward
  (`jvp`, `linearize`, `jacfwd`, wavefront JVP), higher-order (`hvp`,
  `hessian`), checkpointed loops, and algebraic rematerialization (see
  [Automatic differentiation](autodiff.md)). Refused loudly: `break`/`continue`
  over differentiated state, runtime `if` branches with array stores or exits,
  `cumprod`, `convolve`, arbitrary indexed overwrites (`out[idx] = v`), and
  reverse-over-reverse through non-scalar `par.map` bodies.
* **GPUs & scheduling:** Apple Metal lacks hardware `float64` (fails fast at
  compile time under `device_fallback="error"` or warns with CPU fallback);
  parallel bodies that dynamically allocate heap arrays per thread stay on CPU;
  tile sizes are chosen analytically from `TargetProfile` rather than online
  autotuning; chunkwise `TileScan` covers affine and bilinear recurrences rather
  than arbitrary nonlinear scans.

---

**See also:** [Compiler pipeline](internals.md) · [Five-op SSA IR & tiling](primitives.md) · [IR & algebraic graph reference](ir-reference.md)
