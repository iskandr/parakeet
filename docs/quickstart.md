# Getting started

## Requirements and install

* Python 3.11+ and NumPy 2
* A system C compiler: Xcode command line tools on macOS
  (`xcode-select --install`), `gcc` or `clang` on Linux, MinGW-w64 or LLVM on
  Windows

```bash
pip install parakeet
python -c "import parakeet; print(parakeet.available_backends())"
```

`available_backends()` reports `"ok"` for each usable backend or explains what
is missing and how to install it. For GPUs, install `parakeet[metal]` on Apple
Silicon or `parakeet[cuda12]` with an NVIDIA GPU.

## Your first compiled function

Decorate any numerical function with `@par.jit`:

```python
import numpy as np
import parakeet as par


@par.jit
def rms(x):
  return np.sqrt(np.mean(x * x))


x = np.random.rand(1_000_000)
rms(x)  # first call: compiles for (float64, 1-d), then runs
rms(x)  # later calls: straight into cached native code
rms(x.astype(np.float32))  # compiles a separate float32 specialization
```

Compilation takes a few hundred milliseconds per
[type specialization](internals.md#1-specialization) (one compiled native
binary per combination of input dtypes and array ranks, mostly spent in the C
compiler) and is cached on disk across runs. `par.jit` also wraps lambdas or
plain functions directly, and `par.run(fn, *args)` compiles and calls in one
step:

```python
fast_rms = par.jit(lambda x: np.sqrt(np.mean(x * x)))
par.run(rms.fn, x)
```

## Writing the same kernel in different styles

Parakeet compiles NumPy broadcasting (`_numpy`), comprehensions (`_comp`),
explicit loops (`_loop`), and data-parallel operators (`_par`) through the same
compiler pipeline, alongside ordinary Python classes (`@dataclass` and OOP
methods), [`pandas.DataFrame` / `Series`](wrappers.md#4-pandas-parakeetpandas),
and [`scipy`](wrappers.md#2-scipy-parakeetscipy) helpers. Helper functions
inline automatically; they do not need [`@par.jit`](api.md#parakeet.jit):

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

See the [Kernel gallery](gallery.md) for side-by-side comparisons across
smoothing, histograms, tropical products, scans, attention, and cross-entropy.

## Gradients, modules, and optimizers

Wrap any scalar-valued function with [`par.grad`](api.md#parakeet.grad) or
[`par.value_and_grad`](api.md#parakeet.value_and_grad). You can differentiate
plain NumPy functions, dicts/tuples, `@dataclass` records, or ordinary Python
classes.

Parakeet does **not** depend on or wrap PyTorch. For neural-network code,
[`par.nn`](api.md#parakeet.nn) provides a small (~250-line) pure-NumPy
convenience module implementing a PyTorch-inspired subset (`Module`, `Linear`,
`Embedding`, `LayerNorm`, `RMSNorm`, `MultiHeadAttention`, `Sequential`, plus
functional `relu`, `gelu`, `silu`, `softmax`, `log_softmax`, `layer_norm`,
`rms_norm`, `scaled_dot_product_attention`, and `cross_entropy`). Everything in
`par.nn` is ordinary NumPy underneath, so Parakeet's fusion and tiling passes
apply automatically. Layer constructors use NumPy's default RNG automatically
(pass `rng=np.random.default_rng(seed)` only when you want deterministic
weights):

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
x = np.random.randn(128, 32).astype(np.float32)
y = np.random.randn(128, 32).astype(np.float32)

loss_and_grad = par.value_and_grad(mse_loss)
opt = par.optim.Adam(model, lr=1e-3)
loss_val, grads = loss_and_grad(model, x, y)
model = opt.update(model, grads)
```

See [Automatic differentiation](autodiff.md) and [Train nanoGPT](gallery/nanogpt.md)
for both [`par.nn`](api.md#parakeet.nn) and from-scratch functional training loops.

## Sequences, alphabets, and tokenization

To pass character sequences (DNA reads, protein chains, text corpora) into
compiled code without `IntEnum` or dict boilerplate, use
[`par.Alphabet`](api.md#parakeet.Alphabet) (fixed categorical alphabets) or
[`par.Vocab`](api.md#parakeet.Vocab) (corpus-derived tokenizers). Both compile
down to a 256-entry lookup table:

```python
DNA = par.Alphabet("ACGT")
GC = par.Alphabet.mask("GC")
codes = DNA.encode("ACGTGCGT")  # array([0, 1, 2, 3, 2, 1, 2, 3], dtype=uint8)

vocab = par.Vocab.from_text("parakeet compiles numerical python.")
tokens = vocab.encode("parakeet")
```

## Picking a backend

By default (`backend="auto"`), Parakeet parallelizes across all CPU cores.
Backend selection follows strict precedence: **per-call `_backend=` >
per-function `@par.jit(backend=...)` > scoped [`par.options(...)`](api.md#parakeet.options)
/ global `par.config.backend`**. In particular, a function pinned with
`@par.jit(backend="metal")` is *not* overridden by `par.config.backend` or
`par.options(...)` (only by passing `_backend=...` at the call site):

```python
@par.jit
def f(x):
  return x * 2 + 1


par.config.backend = "threads"                 # process-wide default
with par.options(backend="c", num_threads=1):  # scoped override for unpinned functions
  f(x)

@par.jit(backend="metal")                      # pinned per function ("cuda", "gpu", "c", "threads", ...)
def f_gpu(x):
  return x * 2 + 1

f_gpu(x, _backend="c")                         # per-call override (highest precedence)
```

See [Backends and GPUs](backends.md) for Metal, CUDA, and keeping arrays
resident on device with [`par.to_device`](api.md#parakeet.to_device).

## Errors and debugging

Anything outside the supported subset fails at compile time with your exact
source line:

```text
parakeet.errors.UnsupportedError: numpy.fft.fft is not supported in compiled code
  File "demo.py", line 6, in spectrum
    return np.fft.fft(x)
           ^^^^^^^^^^^^^
```

Run any function uncompiled with `f(x, _backend="python")` to check whether an
issue is in your algorithm or the compiler. To inspect the generated C or GPU
kernels, call `rms.specialize(x).source` (see
[Errors and debugging](debugging.md)).

## Where to go next

* [The compiled language](language.md): supported types, `par.nn.Module`,
  `par.Alphabet`/`par.Vocab`, and differences from CPython.
* [Data-parallel operators](operators.md): `map`, `fold`, `scan`, `scatter_add`,
  and `wavefront`.
* [Kernel gallery](gallery.md): runnable four-flavor examples from nearest
  neighbor to attention and nanoGPT.
* [Operators & compilation walkthrough](primitives.md): how Parakeet fuses and
  tiles your code under the hood.
