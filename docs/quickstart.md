# Quickstart

Install Parakeet, compile a NumPy function, inspect the generated specialization
(`spec.algebra`, `spec.footprint`, `spec.ir`), and run on CPU or GPU.

## Install

Requires Python 3.11+, NumPy 2, and a C compiler (`xcode-select --install` on
macOS, `gcc` or `clang` on Linux, MinGW-w64 or LLVM on Windows).

Choose one command for the backend you want to use. Each installs v1.53.36.

```bash
# Multi-core CPU
python -m pip install "https://github.com/iskandr/parakeet/archive/refs/tags/v1.53.36.zip"

# NVIDIA CUDA 12
python -m pip install "parakeet[cuda12] @ https://github.com/iskandr/parakeet/archive/refs/tags/v1.53.36.zip"

# Apple Silicon Metal
python -m pip install "parakeet[metal] @ https://github.com/iskandr/parakeet/archive/refs/tags/v1.53.36.zip"
```

Check which backends are available.

```python
import parakeet as par

print(par.available_backends())
# {'python': 'ok', 'c': 'ok', 'threads': 'ok', ...}
```

---

## Compiling a function

Decorate a numerical function with [`@par.jit`](api.md#parakeet.jit). The first
call specializes on argument dtypes and array ranks (not lengths), fuses and
tiles the expression, compiles native code, and caches the binary on disk.

```python
import numpy as np
import parakeet as par


@par.jit
def rms(x):
  return np.sqrt(np.mean(x * x))


x = np.random.rand(1_000_000)
rms(x)                      # first call: compiles (float64, 1-d), then runs
rms(x)                      # subsequent calls: cached native code
rms(x.astype(np.float32))   # separate float32 specialization
```

To inspect compilation time, run `rms.specialize(x).compile_phases_ms` after
the first call. The [performance guide](performance.md#first-call-and-reuse)
explains how to compare it with the time saved on subsequent calls.

NumPy expressions (`_numpy`), comprehensions (`_comp`), explicit loops (`_loop`),
and data-parallel operators (`_par`) compile through the same pipeline; helper
functions inline automatically without `@par.jit`:

=== "NumPy (`_numpy`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:nearest_numpy"
    ```

=== "Comprehension (`_comp`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:nearest_comp"
    ```

=== "Loop (`_loop`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:nearest_loop"
    ```

=== "Operators (`_par`)"

    ```python
    --8<-- "examples/algebraic_gallery.py:squared_distance"
    --8<-- "examples/algebraic_gallery.py:nearest_par"
    ```

---

## Inspecting a specialization

Types, ranks, layouts, inferred algebraic laws, and memory estimates belong to
each [`Specialization`](api.md#parakeet.Specialization):

```python
spec = rms.specialize(x)
print(spec.algebra)             # inferred algebraic laws & AlgebraicGraph
print(spec.footprint.format())  # estimated peak live input + intermediate bytes
print(spec.operators)           # coordinate-indexed IR before optimization
print(spec.ir)                  # lowered loop IR after all passes
print(spec.source)              # generated host C source

# Rewrites that fired on a kernel
print(par.show_rewrite(nearest_numpy, q, r).summary())
```

To inspect algebraic properties without compiling native code, call
`par.inspect_algebraic_properties(fn, *args)`.

---

## GPU residency

Move arrays once with [`par.to_device`](api.md#parakeet.to_device) and run the
same `@par.jit` function under [`par.options`](api.md#parakeet.options) so
repeated calls stay resident on the GPU without host round-trips:

```python
x_gpu = par.to_device(x.astype(np.float32), backend="cuda")  # or "metal"

with par.options(backend="cuda"):
  y_gpu = rms(x_gpu)

y_host = par.to_host(y_gpu)
```

Backend precedence is strict: **per-call `_backend=`** > **per-function
`@par.jit(backend=...)`** > **scoped `par.options(...)` / global
`par.config.backend`**.

---

## 5. Differentiate with `par.value_and_grad`

[`par.grad`](api.md#parakeet.grad) and
[`par.value_and_grad`](api.md#parakeet.value_and_grad) differentiate NumPy code,
loops, dicts/tuples, `@dataclass` records, and pure-NumPy
[`par.nn.Module`](api.md#parakeet.nn) trees — compiling forward pass, backward
pass, and optimizer into one native function:

```python
class TwoLayerMLP(par.nn.Module):
  def __init__(self, width, hidden):
    self.fc1 = par.nn.Linear(width, hidden)
    self.fc2 = par.nn.Linear(hidden, width)

  def __call__(self, x):
    return self.fc2(np.tanh(self.fc1(x)))


def mse_loss(model, x, y):
  return np.mean((model(x) - y) ** 2)


model = TwoLayerMLP(width=32, hidden=64)
loss_and_grad = par.value_and_grad(mse_loss)
opt = par.optim.Adam(model, lr=1e-3)

loss_val, grads = loss_and_grad(model, x_batch, y_batch)
model = opt.update(model, grads)
```

---

## 6. Compile a native PyTorch `nn.Module`

If you already have a PyTorch model, pass it directly to `par.jit(model)`.
Parakeet borrows CPU and CUDA tensors zero-copy on PyTorch's active stream and
integrates directly with `loss.backward()` and PyTorch optimizers:

```python
import torch
import parakeet as par

model = torch.nn.Sequential(
  torch.nn.Linear(64, 128),
  torch.nn.GELU(),
  torch.nn.Linear(128, 16),
).cuda()

compiled = par.jit(model)
out = compiled(torch.randn(32, 64, device="cuda"))
out.square().mean().backward()  # populates model parameters' .grad
```

---

---

**Next:** [Arrays, types & Python subset](language.md) defines the compiled core
model — data-parallel arrays, scalar types, control flow, specialization rules,
and compile-time Python structs. *(Jump directly to [PyTorch & autograd](pytorch.md)
or [Backends, GPUs & VRAM streaming](backends.md) if you already have a model.)*
