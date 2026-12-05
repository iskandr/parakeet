# Design, boundaries, and history

Numerical Python sits between two execution models. NumPy provides concise
array notation and fast per-call kernels, but composing operations allocates
intermediates and sweeps DRAM on every step, while code outside ufuncs falls
back to CPython loops. General C and CUDA compilers emit fast scalar loops, but
once array expressions are flattened into imperative loops, high-level structure
(independence, associativity, distributivity, reuse) is lost and must be
recovered by dependence analysis.

Parakeet keeps array programs in algebraic operator form (`Index*` / core
operators plus [`AlgebraicGraph`](ir-reference.md#parakeet.transforms.algebraic_graph.AlgebraicGraph)) through optimization and differentiation:

1. **Call-time specialization on types, layouts, and shape buckets.** Python
   functions act as templates specialized on argument dtypes, array ranks,
   layouts, and container schemas. Static parameters (`axis=`, tuple length,
   size-1 broadcast axes) specialize automatically; finite power-of-2 shape
   buckets (`DimInfo`) let aligned dimensions share one branchless tiled binary.
2. **Direct elaboration into coordinate-indexed operators.** NumPy expressions,
   comprehensions, PyTorch modules, pandas DataFrames, and `par.*` calls
   elaborate directly into coordinate-indexed operators, folding broadcasts,
   transposes, and slices into index arithmetic with no separate middle-end
   indexification pass.
3. **Algebraic optimization before lowering.** Property inference, Generalized
   Variable Elimination (GVE), contraction-marginal and contraction-scan
   pushdown, fusion, rescaled monoidal tiling (FlashAttention, Cut
   Cross-Entropy, RBF), and chunkwise State-Space Duality run on the operator IR
   under explicit soundness guards.
4. **Memory-hierarchy tiling and deep-model scaling.** Repeated homogeneous
   blocks outline into [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) for $O(1)$ compile time in depth; CUDA combines
   NVRTC, Direct PTX (`cuda_compiler="ptx"`), `cublasLt`, TF32 WMMA, Concurrent
   CUDA Graph DAGs, and live `memory_budget="auto"` out-of-core chunking.
5. **Inspectable, fail-loud compilation.** Unsupported constructs raise a
   source-located `CompileError` instead of silently falling back; every pass
   is checked by [`par.verify`](api.md#parakeet.verify) and inspectable via `spec.algebra`,
   `spec.footprint`, [`par.show_rewrite`](api.md#parakeet.show_rewrite), and [`par.find_broken_transform`](api.md#parakeet.find_broken_transform).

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
checking, [`AlgebraicGraph`](ir-reference.md#parakeet.transforms.algebraic_graph.AlgebraicGraph) property inference and GVE, composable automatic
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
  [Library adapters](wrappers.md), and the auto-generated
  [Supported functions](supported.md) reference.
* **Automatic differentiation:** reverse ([`par.grad`](api.md#parakeet.grad), [`par.vjp`](api.md#parakeet.vjp), [`par.jacrev`](api.md#parakeet.jacrev)), forward
  ([`par.jvp`](api.md#parakeet.jvp), [`par.linearize`](api.md#parakeet.linearize), [`par.jacfwd`](api.md#parakeet.jacfwd), wavefront JVP), higher-order ([`par.hvp`](api.md#parakeet.hvp),
  [`par.hessian`](api.md#parakeet.hessian)), checkpointed loops, and algebraic rematerialization (see
  [Automatic differentiation](autodiff.md)). Refused loudly: `break`/`continue`
  over differentiated state, `convolve`, and non-differentiable custom/opaque primitives.
* **GPUs & scheduling:** Apple Metal lacks hardware `float64` (fails fast at
  compile time under `device_fallback="error"` or warns with CPU fallback);
  parallel bodies that dynamically allocate heap arrays per thread stay on CPU;
  tile sizes are chosen analytically from [`TargetProfile`](api.md#parakeet.TargetProfile) rather than online
  autotuning; chunkwise `TileScan` covers affine and bilinear recurrences rather
  than arbitrary nonlinear scans.

---

**See also:** [Compiler pipeline](internals.md) · [Five-op SSA IR & tiling](primitives.md) · [IR & algebraic graph reference](ir-reference.md)
