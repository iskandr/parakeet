# Automatic differentiation

This page covers Parakeet's composable forward-, reverse-, and higher-order
differentiation APIs. Because Parakeet differentiates directly on the
[5-op value-level SSA / coordinate-driven operator IR](primitives.md)
**before** `IndexTile` locality scheduling — not via a separate backward runtime
— forward passes, VJPs, JVPs, and Hessians all flow through the same algebraic
simplification, general rematerialization, outlining, unified CPU/GPU tiling,
and alias-safe late bufferization pipeline.

## Forward mode vs. reverse mode

For `f: Rⁿ → Rᵐ` with Jacobian `J` (`m × n`):

* **Reverse mode (`par.grad`, `par.vjp`, `par.jacrev`)** computes `uᵀ · J` in
  cost proportional to **outputs `m`**. Best when `n ≫ m` (scalar losses,
  training loops, inverse problems).
* **Forward mode (`par.jvp`, `par.linearize`, `par.jacfwd`)** computes `J · v`
  in cost proportional to **inputs `n`** with **`O(1)` extra memory** and no
  backward tape — including through long loops and N-D wavefronts.

<figure markdown="span">
  ![Forward-mode JVP vs reverse-mode VJP](assets/diag-autodiff-modes.svg)
  <figcaption><strong>Figure 1.</strong> Forward-mode JVP propagates tangents in one O(1)-memory pass (best when outputs m &gt;&gt; inputs n); reverse-mode VJP pulls cotangents back from scalar losses (best when inputs n &gt;&gt; outputs m).</figcaption>
</figure>

The two modes are exact linear transposes of each other:

<div class="pk-eq">
⟨ jvp(f, x, v), u ⟩  =  ⟨ v, vjp(f, x)(u) ⟩
</div>

---

## API summary

| API | Mode | What it computes |
|---|---|---|
| `par.grad(f, wrt=0)` | Reverse | Gradient of a scalar loss by position (`0`) or parameter name (`"w"`) |
| `par.value_and_grad(f, wrt=0)` | Reverse | Forward scalar value and gradient in one compiled call |
| `par.vjp(f, *primals)` | Reverse | `(y, pullback)` for array, tuple, record, or `RaggedArray` outputs |
| `par.jvp(f, primals, tangents)` | Forward | Directional derivative `(f(*primals), J · tangents)` in one pass |
| `par.linearize(f, *primals)` | Forward | Forward value `y` plus reusable linear map `v -> J · v` |
| `par.linear_transpose(L, *example_inputs)` | Transpose | Exact linear adjoint `u -> Lᵀ(u)` of a linear function `L` |
| `par.hvp(f, primals, tangents)` | Fwd-over-rev | Hessian-vector product `H(x) · v` in one fused pass |
| `par.jacfwd(f)` / `par.jacrev(f)` | Fwd / Rev | Full Jacobian (`jacfwd` for `n ≤ m`, `jacrev` for `m < n`) |
| `par.hessian(f, argnum=0)` | Fwd-over-rev | Full Hessian matrix |
| `@par.checkpoint` | Memory | Recompute a block during backprop instead of saving intermediates |
| `@par.jit(jvp=..., vjp=...)` | Custom | Attach custom forward or reverse rules directly |
| `@par.jvp_for(fn)` / `@par.vjp_for(fn)` | Custom | Register custom AD rules on an existing function |
| `par.stop_gradient(x)` | Control | Zero-copy detach from forward and reverse AD |
| `@par.torch_op` | PyTorch | Expose any pure Parakeet function as a `torch.autograd.Function` |

---

## Reverse, forward & higher-order examples

```python
import numpy as np
import parakeet as par


def loss(w, b, x, y):
  return np.mean((np.tanh(x @ w + b) - y) ** 2)


# Reverse mode by position or parameter name
gw = par.grad(loss)(w, b, x, y)
val, (gw, gb) = par.value_and_grad(loss, wrt=("w", "b"))(w, b, x, y)

# Forward mode (O(1) extra memory) and general multi-output VJP
y, dy = par.jvp(lambda w_: np.tanh(x @ w_), (w,), (vw,))
y, pullback = par.vjp(lambda w_: np.tanh(x @ w_), w)
(gw_from_vjp,) = pullback(u)

# Forward-over-reverse Hessian-vector product
hv = par.hvp(lambda w_: loss(w_, b, x, y), w, vw)
```

Differentiated inputs may be floats, float/complex arrays (Wirtinger
derivatives), `RaggedArray`s, or arbitrarily nested tuples, `NamedTuple`s,
fixed-key dicts, `@dataclass`es, plain Python classes, and `par.nn.Module`
trees (integer/boolean/string fields pass through as zero-tangent leaves).

Calling `par.grad` inside `@par.jit` compiles forward pass, backward pass, and
optimizer updates into one native binary:

```python
@par.jit
def train_steps(w, b, x, y, lr, steps):
  for _ in range(steps):
    gw, gb = par.grad(loss, wrt=("w", "b"))(w, b, x, y)
    w = w - lr * gw
    b = b - lr * gb
  return w, b
```

---

## Supported ops, loops & wavefront JVP

| Category | Support |
|---|---|
| Arithmetic & math | All ufuncs, broadcasting, `where`, `clip`, `abs` (ties in `min`/`max`/`abs`/`topk` split derivatives equally) |
| Reductions & scans | `sum`, `mean`, `var`, `std`, `max`, `min`, `prod` (zero-safe), `cumsum`, `par.reduce`, `par.fold`, `par.scan`, `segmented_logsumexp`, `nested_segmented_logsumexp` |
| Linear algebra | `@`, `dot`, `matmul`, `einsum`; `det`, `inv`, `solve`, `cholesky` (rev + fwd); `eigh`, `eigvalsh`, `svd`, `pinv` (rev) |
| Views, gather & scatter | Slicing, `.T`, `reshape`, `transpose`, gather `x[idx]` (adjoint is `IndexScatter`), `par.scatter_add` (adjoint is gather), `sort`, `par.topk` |
| Wavefronts & DP | **Wavefront JVP:** `par.jvp` linearizes the scalar body of `IndexWavefront` and carries tangents on the same parallel hyperplanes on CPU & CUDA. `par.soft_align` provides `O(√M · N)` checkpointed reverse AD. |
| Loops & branches | Small static `for` unrolls; long/dynamic `for` uses `O(√T)` checkpointed reverse (constant IR size); `while` uses `O(log T)` stride-doubling checkpoints; pure runtime `if`/`else` selects values and adjoints |

---

## Pre-tile SSA differentiation, rematerialization & `@par.checkpoint`

Parakeet follows a single-owner pass order: **autodiff differentiates the
value-level operator graph *before* `IndexTile` scheduling and late
`bufferize`**.

* **General rematerialization policy:** when differentiating a pure `Map`
  intermediate whose element count exceeds its producers (for example `M × N`
  attention scores from `Q: M × D, K: N × D`, or `M × V` cross-entropy logits
  from `H: M × D, W: D × V`), AD marks it rematerializable and saves only
  compact `O(M)` / `O(M · D)` summaries (`(Q, K, V, O, m, l)` or
  `(H, W, targets, lse)`).
* **One unified `IndexTile` scheduler for forward and backward:** because the
  emitted VJP uses standard `Map` / `Reduce` / `Scatter` / `Recur` nodes, the
  exact same tiled streaming monoid scheduler tiles both forward and backward
  passes across softmax, softcap, ALiBi, sigmoid, RBF, L1 attention, and Cut
  Cross-Entropy (and composes cleanly with `par.hvp`).
* **Exact structural adjoints:**
  * Repeated gathers (`X[idx[i]]`) and partial injective slices
    (`X[start + i * step]`) emit `Scatter(Fold(add))` initialized to zeros,
    summing duplicate cotangents accurately and leaving untouched positions zero.
  * Nonlinear `Recur` / `IndexWavefront` operators preserve $O(\sqrt{T})$ /
    $O(\sqrt{M + N})$ hyperplane checkpointing and differentiate along the
    reversed offset cone (`-δ`) with singular-subderivative guards.
* **Copy-on-write primal safety during late `bufferize`:** functional SSA
  updates (`SetItem`, `SetSlice`) reuse buffers in-place only when no saved AD
  primal or later consumer remains live past the mutation point.
* **`@par.checkpoint`:** decorate any helper block to recompute its forward
  intermediates during reverse AD instead of storing them.

See [Algebraic rematerialization](algebra.md#algebraic-rematerialization) and
the [compiler architecture overview](internals.md) for details.

---

## Custom AD rules & PyTorch `torch_op`

Attach custom JVP or VJP rules directly on `@par.jit` (or register them on an
existing function with `@par.jvp_for(fn)` / `@par.vjp_for(fn)`):

```python
def smooth_relu_jvp(x, dx):
  return np.maximum(x, 0.0), dx / (1.0 + np.exp(-x))


def smooth_relu_vjp(x):
  return np.maximum(x, 0.0), lambda dy: dy / (1.0 + np.exp(-x))


@par.jit(jvp=smooth_relu_jvp, vjp=smooth_relu_vjp)
def smooth_relu(x):
  return np.maximum(x, 0.0)
```

To embed a pure Parakeet/NumPy function inside a PyTorch autograd graph (CPU or
CUDA, with zero-copy stream sharing and autocast support), decorate it with
[`@par.torch_op`](pytorch.md#custom-autograd-ops-with-partorch_op):

```python
@par.torch_op
def gated_gather(table, row_ids, weight):
  return np.tanh(table[row_ids] * weight)
```

---

## Fail-loud guarantees

Parakeet never silently drops gradients. In-place overwrites of tensors still
required by an earlier backward rule, unsupported ops (`np.cumprod`,
`np.convolve`, arbitrary indexed overwrites `out[idx] = v`), or `break`/`continue`
over differentiated state raise a source-located `UnsupportedError` at compile
time.

---

**Next:** [Backends, GPUs & VRAM streaming](backends.md) explains how the same
compiled forward and backward IR executes across multi-core CPU, Apple Metal,
and NVIDIA CUDA.
