# Quickstart

This page gets you from install to compiled NumPy, specialization introspection
(`spec.algebra`, `spec.footprint`, `spec.ir`), GPU residency, automatic
differentiation, and native PyTorch `nn.Module` compilation in five minutes.

## 1. Install and check backends

Requires Python 3.11+, NumPy 2, and a C compiler (`xcode-select --install` on
macOS, `gcc`/`clang` on Linux, MinGW-w64 or LLVM on Windows).

```bash
pip install parakeet              # Multi-core CPU
pip install "parakeet[cuda12]"    # + NVIDIA CUDA
pip install "parakeet[metal]"     # + Apple Silicon Metal
```

Check which backends are ready on your machine:

```python
import parakeet as par

print(par.available_backends())
# {'python': 'ok', 'c': 'ok', 'threads': 'ok', ...}
```

---

## 2. Your first `@par.jit` function

Decorate any numerical function with [`@par.jit`](api.md#parakeet.jit). On the
first call, Parakeet specializes on input dtypes and array ranks (not lengths),
fuses and tiles the expression, compiles native code, and caches it on disk.

```python
import numpy as np
import parakeet as par


@par.jit
def rms(x):
  return np.sqrt(np.mean(x * x))


x = np.random.rand(1_000_000)
rms(x)                      # first call: compiles (float64, 1-d), then runs
rms(x)                      # subsequent calls: straight into cached native code
rms(x.astype(np.float32))   # compiles a separate float32 specialization
```

Parakeet compiles NumPy expressions (`_numpy`), comprehensions (`_comp`),
explicit loops (`_loop`), and data-parallel operators (`_par`) through the same
pipeline — helper functions inline automatically without `@par.jit`:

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

## 3. Inspect a specialization: algebra, footprint, IR & code

Because Parakeet compiles per specialization — inferring types, ranks, layouts,
and algebraic laws together for a given set of argument types — everything
about a compiled kernel lives on its `Specialization` object:

```python
spec = rms.specialize(x)
print(spec.algebra)             # inferred algebraic laws & AlgebraicGraph
print(spec.footprint.format())  # estimated peak live input + intermediate bytes
print(spec.operators)           # coordinate-driven Index* IR before optimization
print(spec.ir)                  # lowered loop IR after all passes
print(spec.source)              # generated host C source

# See which algebraic rewrites fired on a kernel
print(par.show_rewrite(nearest_numpy, q, r).summary())
```

*(Need to inspect algebraic properties on a plain Python function without
compiling native code? Call the convenience wrapper
`par.inspect_algebraic_properties(fn, *args)`.)*

---

## 4. Run on GPU with device residency

Move arrays once with [`par.to_device`](api.md#parakeet.to_device) and run the
exact same `@par.jit` function under [`par.options`](api.md#parakeet.options) so
repeated calls stay resident on the GPU with zero host round-trips:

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
