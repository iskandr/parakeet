# Migrating from Parakeet 0.x

Parakeet 1.x is a ground-up rewrite for Python 3.11+ and NumPy 2. Core
decorators (`@par.jit`), operators (`map`, `reduce`, `scan`, `allpairs`), and
diagnostics retain their names, and most 0.x programs run after standard Python
2 → 3 updates (`xrange` → `range`, `/` → `//` for integer division).

| Parakeet 0.x | Parakeet 1.x |
|---|---|
| Python 2.7, `dsltools`, `appdirs` | Python 3.11+, NumPy 2, zero other hard dependencies |
| `config.backend = "openmp"` | Still works; default `"auto"` needs no OpenMP |
| `"llvm"` backend | Removed (replaced by host C, Metal, NVRTC, Direct PTX) |
| `"interp"` backend | `"python"` (runs original function uncompiled) |
| `"cuda"` via PyCUDA + `nvcc` | `"cuda"` via CuPy + zero-header NVRTC / Direct PTX / `cublasLt`; new `"metal"` backend |
| `@macro`, `@typed_macro`, `@staged_macro` | `@macro` receives `(elab, *compile_time_values)`; static params like `axis` specialize automatically |
| `parakeet.testing_helpers` | `parakeet.testing` |
| `config.opt_fusion`, `print_specialized_function`, `print_generated_code`, `opt_verify`, `compiler_path` | Still accepted as aliases of `fusion`, `print_ir`, `print_code`, `verify`, `cc` |
| `typed_repr`, `specialize`, `run_python_fn`, `find_broken_transform` | Still supported (plus `f.specialize(*args)`, [`par.show_rewrite`](api.md#parakeet.show_rewrite), [`par.inspect_algebraic_properties`](api.md#parakeet.inspect_algebraic_properties)) |

## Behavioral differences

* **NumPy 2 (NEP 50) types:** Python scalars no longer upcast `float32` arrays;
  `bool + bool` and integer `**` match NumPy 2.
* **Bounds checking on by default:** out-of-bounds accesses raise `IndexError`
  (disable with `bounds_check=False`).
* **True NumPy views & live globals:** slicing aliases caller memory, in-place
  updates mutate caller arrays, and globals are read on every call.
* **Proven-associativity reductions:** [`par.reduce`](api.md#parakeet.reduce) parallelizes only when
  associativity is proven by algebraic property inference; non-associative
  combiners run strictly left-to-right.
* **`imap(f, shape)`:** unpacks multi-axis coordinates when `f` accepts
  `len(shape)` arguments, or passes a tuple when `f` takes a single argument.

---

## Removed in 1.43+: `par.dsl.program` and StableHLO export

The optional `ArrayProgram` / StableHLO module (`parakeet/array_program.py`)
has been removed so the compiler stays focused on one native `@par.jit`
pipeline. All core `par.*` and `par.dsl.*` data-parallel operators (`map`,
`reduce`, `imap`, `ireduce`, `fold`, `scan`, `parfor`, `allpairs`, `filter`,
`scatter_add`, `flatmap`, `wavefront`, `show_rewrite`, etc.) remain unchanged.

| Removed API | Replacement |
|---|---|
| `par.dsl.program`, `ArrayProgram` | `@par.jit` on ordinary NumPy / `par.*` Python functions |
| `par.dsl.TensorSpec` | Dynamic call-time specialization via `@par.jit` (arrays specialize on dtype/rank/layout automatically) |
| `par.dsl.for_loop` | Standard Python `for i in range(n):` inside `@par.jit` |
| `par.dsl.cond` | Standard Python `if` / `else` or `np.where` inside `@par.jit` |
| `par.dsl.einsum`, `par.dsl.gather` | `np.einsum` and standard indexing `x[idx]` inside `@par.jit` |
| `backend="stablehlo"`, `prog.stablehlo()` | Native Parakeet CPU / Metal / CUDA backends (use JAX directly when targeting XLA/PJRT) |

### Porting `@par.dsl.program` to `@par.jit`

```python
# Before (removed)
import numpy as np
import parakeet.dsl as dsl

@dsl.program(dsl.TensorSpec((32, 8), np.float32), dsl.TensorSpec((8, 8), np.float32))
def advance(rows, weights):
  return dsl.for_loop(4, lambda i, state, w: (state @ w).tanh(), rows, weights)
```

```python
# After (supported across CPU, Metal, and CUDA)
import numpy as np
import parakeet as par

@par.jit
def advance(rows, weights):
  state = rows
  for _ in range(4):
    state = np.tanh(state @ weights)
  return state
```
