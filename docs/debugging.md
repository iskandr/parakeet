# Errors and debugging

Parakeet fails loudly on unsupported constructs at compile time and raises
standard Python exceptions with source locations at runtime — even from inside
parallel CPU loops and GPU kernels.

## Compile-time errors

Anything outside Parakeet's compiled subset raises a subclass of
`parakeet.CompileError` with the exact source line, caret, and inlined call
chain (also accessible programmatically via `err.location` and `err.call_chain`):

| Exception | Meaning |
|---|---|
| `UnsupportedError` | Python, NumPy, or library feature outside the compiled subset |
| `TypeInferenceError` (also `TypeError`) | Incompatible types across branches or invalid argument signature |
| `StaticValueError` (also `ValueError`) | A compile-time parameter (`axis`, `dtype`, `shape` length, dict key) is dynamic or invalid |
| `BackendUnavailable` | Requested backend is unavailable or a loop violates the GPU target semantic hull |

```text
parakeet.errors.TypeInferenceError: indices must be a scalar, got str 'a'
  File "model.py", line 15, in helper
    return v[k] * 2
           ^^^^
called from
  File "model.py", line 21, in outer
    total += helper(x, "a")
             ^^^^^^^^^^^^^^
```

## Runtime errors

Compiled CPU and GPU code frees temporary buffers and raises normal Python
exceptions pointing to the failing line:

| Condition | Exception |
|---|---|
| Out-of-bounds array index | `IndexError` |
| Broadcast mismatch, bad `reshape`, ragged `map` output, empty unseeded reduction, writing to read-only array | `ValueError` |
| Scalar `/`, `//`, `%` by zero on Python numbers | `ZeroDivisionError` |
| Failed `assert` | `AssertionError` |
| Allocation failure or unstreamable `vram_budget_bytes` overflow | `MemoryError` |

*(NumPy array division matches NumPy: integer division by zero yields `0`, float
division by zero yields `inf`/`nan`.)*

---

## Debugging & inspection workflow

### 1. Compare against uncompiled Python

Run any `@par.jit` function directly in CPython with `_backend="python"` to
separate an algorithm bug from a compilation issue:

```python
expected = my_fn(x, y, _backend="python")
actual = my_fn(x, y)
```

### 2. Inspect a specialization: properties, footprint, IR & code

Because types, layouts, memory footprints, and algebraic laws are all inferred
per specialization, inspect them directly on `spec = my_fn.specialize(x, y)`:

```python
import parakeet as par

spec = my_fn.specialize(x, y)
print(spec.algebra)             # inferred algebraic laws & AlgebraicGraph
print(spec.footprint.format())  # peak live input + intermediate buffer bytes
print(spec.operators)           # Index* operator IR before middle-end passes
print(spec.ir)                  # lowered loop IR after all passes
print(spec.source)              # generated host C source
print(spec.kernels)             # generated CUDA / Metal kernels (empty on CPU)

# See which algebraic rewrites & monoidal tiles triggered
print(par.show_rewrite(my_fn, x, y).summary())
```

Convenience standalone wrappers (which avoid compiling native C/CUDA code when
you only want algebraic laws or an offline footprint estimate):
`par.inspect_algebraic_properties(fn, x, y)` and
`par.estimate_memory_footprint(fn, x, y)`.

Set `PARAKEET_PRINT_OPERATORS=1`, `PARAKEET_PRINT_IR=1`, or
`PARAKEET_PRINT_CODE=1` to dump IR or generated C globally.

### 3. Verify IR invariants & bisect passes

`PARAKEET_VERIFY=1` (enabled by default via `par.config.verify = True`) runs
[`par.verify`](api.md#parakeet.verify) before passes, after every middle-end pass, and after lowering.

To isolate a suspicious optimization pass, disable individual passes with
`par.options(skip_transforms=...)` or bisect automatically with
[`par.find_broken_transform`](api.md#parakeet.find_broken_transform):

```python
# Temporarily skip specific middle-end passes (see parakeet.transforms.pipeline.names())
with par.options(skip_transforms=("monoidal tiling", "algebraic graph rewrites")):
  out = my_fn(x, y)

# Automatically enable fusion, each pass, C optimization, threads, and GPU one by one
# and report the first stage whose output diverges from Python (or `expected`)
print(par.find_broken_transform(my_fn, (x, y)))
```

If you ever encounter an `InternalError` or `CCompilerError`, the error message
includes the saved path to the generated source file — please attach it when
opening a GitHub issue.

---

**See also:** [Configuration reference](configuration.md) · [Compiler pipeline](internals.md) · [Rewrite rules catalog](rewrites.md)
