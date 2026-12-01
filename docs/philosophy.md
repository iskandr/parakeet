# Design, boundaries, and history

## Why Parakeet is built this way

Numerical Python sits between two worlds. **NumPy** gives concise, readable
code and fast C/Fortran kernels for individual operations, but composing
expressions allocates temporary arrays and sweeps DRAM on every step, and any
algorithm that does not fit a built-in ufunc falls back to slow CPython loops.
**C/CUDA compilers** generate fast scalar loops, but once array code is
flattened into imperative `for`-loops, high-level structure (independence,
associativity, data reuse) is lost and must be painfully recovered by
dependence analysis.

Parakeet bridges that gap with one guiding idea: **keep array programs in
algebraic operator form (data-parallel "adverbs" such as map, reduce, and scan
over explicit index spaces) all the way through optimization.** That single
design choice unifies the core principles of the compiler:

1. **Specialize on types, values, and shape buckets at call time.** Python
   functions act as templates specialized on argument dtypes, array ranks,
   layouts, and container structure. Compile-time parameters (`axis=`, tuple
   length, size-1 broadcast dimensions) specialize automatically, and tiled GPU
   schedules propagate power-of-2 shape buckets and divisibility so aligned
   sizes share one branchless binary.
2. **Normalize everything into coordinate-driven primitives.** NumPy
   expressions, comprehensions, matrix products, `einsum`, and `par.*` calls
   all indexify into coordinate-driven primitives (`IndexMap`, `IndexReduce`,
   `IndexScan`, `IndexFilter`, `IndexExpand`, `IndexScatter`, `IndexWavefront`),
   turning broadcasts, transposes, and slices into plain index arithmetic
   ([Operators & compilation walkthrough](primitives.md)).
3. **Fuse algebraically before lowering to loops.** Vertical, nested, filter,
   sibling, and online fusion operate directly on the operator IR with explicit
   alias, single-use cost, and associativity guards
   ([Rewrite rules catalog](rewrites.md)).
4. **Tile for cache and GPU shared memory from one IR.** Reduction interchange,
   [`IndexTile`](primitives.md#tile) cache/register blocking, GPU SRAM staging,
   hardware matrix units (Metal `simdgroup_matrix`, CUDA TF32 WMMA), and
   Parakeet's [algebraic rewrites](algebra.md) all run on the same operator IR
   before codegen.
5. **Inspectable, fail-loud compilation.** Unsupported constructs raise a
   source-located `CompileError` instead of silently falling back; every pass
   is verified by `par.verify` and inspectable via `par.show_rewrite`,
   `f.specialize()`, and `par.find_broken_transform`.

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
checking, Apple Metal and NVIDIA CUDA backends, composable automatic
differentiation, and [algebraic monoidal tiling](algebra.md).

---

## Current boundaries

Parakeet compiles a statically typed numerical subset of Python rather than all
of CPython or SciPy. Canonical, up-to-date feature tables live on their
dedicated reference pages so they stay in sync with the codebase:

* **Python language, types, and rank/shape rules:** see
  [The compiled language](language.md) (scalar/array types, compile-time dicts
  and sets, `RaggedArray`, `par.nn.Module` / `@dataclass` records, control flow,
  and unsupported constructs).
* **Wrapped libraries (`numpy`, `scipy`, `arrow`, `pandas`):** see
  [Library wrappers & Arrow / pandas](wrappers.md) and the auto-generated
  [Supported functions](supported.md) reference.
* **Automatic differentiation:** reverse mode (`grad`, `vjp`, `jacrev`),
  forward mode (`jvp`, `linearize`, `jacfwd`), higher-order AD (`hvp`,
  `hessian`), checkpointed loops, and algebraic rematerialization (see
  [Automatic differentiation](autodiff.md)). Refused loudly: `break`/`continue`
  over differentiated state, runtime `if` branches with array stores or exits,
  `cumprod`, `convolve`, arbitrary indexed overwrites (`out[idx] = v`), and
  reverse-over-reverse through non-scalar `par.map` bodies.
* **GPUs & locality:** Apple Metal lacks hardware `float64` (falls back to CPU
  with a warning); parallel bodies that dynamically allocate arrays per thread
  run on CPU; standalone GPU GEMMs use Parakeet's tiled kernels rather than
  cuBLAS; tile sizes are chosen analytically from `TargetProfile` rather than
  online autotuning; chunkwise `TileScan` covers affine and bilinear
  recurrences rather than arbitrary scans.

---

**Next:** [Compiler pipeline](internals.md) walks through specialization,
elaboration, middle-end passes, lowering, and code generation end to end.
