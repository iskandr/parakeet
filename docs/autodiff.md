# Automatic differentiation

Parakeet differentiates functions during staged elaboration and emits forward
and reverse derivatives as ordinary coordinate-indexed operators rather than
running a separate backward interpreter. Forward passes, VJPs, JVPs, and
Hessians go through the same fusion, algebraic rematerialization, outlining,
and CPU/GPU tiling passes.

## Forward mode vs. reverse mode

For `f: Rⁿ → Rᵐ` with Jacobian `J` (`m × n`):

* **Reverse mode ([`par.grad`](api.md#parakeet.grad), [`par.vjp`](api.md#parakeet.vjp), [`par.jacrev`](api.md#parakeet.jacrev))** computes `uᵀ · J` in
  cost proportional to **outputs `m`**. Best when `n ≫ m` (scalar losses,
  training loops, inverse problems).
* **Forward mode ([`par.jvp`](api.md#parakeet.jvp), [`par.linearize`](api.md#parakeet.linearize), [`par.jacfwd`](api.md#parakeet.jacfwd))** computes `J · v`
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
| `par.vjp(f, *primals)` | Reverse | `(y, pullback)` for array, tuple, record, or [`RaggedArray`](api.md#parakeet.RaggedArray) outputs |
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
derivatives), [`RaggedArray`](api.md#parakeet.RaggedArray)s, or arbitrarily nested tuples, `NamedTuple`s,
fixed-key dicts, `@dataclass`es, plain Python classes, and `par.nn.Module`
trees (integer/boolean/string fields pass through as zero-tangent leaves).

Calling [`par.grad`](api.md#parakeet.grad) inside `@par.jit` compiles forward pass, backward pass, and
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
| Reductions & scans | `sum`, `mean`, `var`, `std`, `max`, `min`, `prod` (zero-safe), `cumsum`, [`par.reduce`](api.md#parakeet.reduce), [`par.fold`](api.md#parakeet.fold), [`par.scan`](api.md#parakeet.scan), `segmented_logsumexp`, `nested_segmented_logsumexp` |
| Linear algebra | `@`, `dot`, `matmul`, `einsum`; `det`, `inv`, `solve`, `cholesky` (rev + fwd); `eigh`, `eigvalsh`, `svd`, `pinv` (rev) |
| Views, gather & scatter | Slicing, `.T`, `reshape`, `transpose`, gather `x[idx]` (adjoint is [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter)), [`par.scatter_add`](api.md#parakeet.scatter_add) (adjoint is gather), `sort`, [`par.topk`](api.md#parakeet.topk) |
| Wavefronts & DP | **Wavefront JVP & checkpointed N-D VJP:** [`par.jvp`](api.md#parakeet.jvp) linearizes the scalar body of [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront) and carries tangents on the same parallel hyperplanes on CPU & CUDA. Scalar-returning N-D [`Recur`](ir-reference.md#parakeet.ssa.ir.Recur) uses `O(√span)` checkpointed hyperplane-band reverse AD (`parakeet/ssa/autodiff.py`), and [`par.soft_align`](api.md#parakeet.soft_align) provides `O(√M · N)` checkpointed reverse AD. |
| Loops & branches | Small static `for` unrolls; long/dynamic `for` uses `O(√T)` checkpointed reverse (constant IR size); `while` uses `O(log T)` stride-doubling checkpoints; pure runtime `if`/`else` selects values and adjoints |

---

## Data-parallel rematerialization & `@par.checkpoint` {#algebraic-rematerialization-parcheckpoint}

Rather than saving quadratic forward tapes, Parakeet's 5-op SSA autodiff
(`parakeet/ssa/autodiff.py`) rematerializes dominating pure [`Map`](ir-reference.md#parakeet.ssa.ir.Map) producers and
pairs with post-AD monoidal tile fusion (`monoid_bwd.py` and `monoid_tile.py`,
including zero-$O(T^2)$ attention JVP and HVP) to emit tiled recomputation:

* **Attention (`flash_monoid_bwd` & attention HVP):** saves `(Q, K, V, O, lse)`
  (`O(T · D)`), recomputing `P = exp(S − lse)` tile-by-tile across softmax,
  softcap, ALiBi, sigmoid, RBF, and L1 attention (and composes with [`par.hvp`](api.md#parakeet.hvp)).
* **Cut Cross-Entropy (`cce_bwd`):** saves `(H, W, targets, lse)`, avoiding the
  `M × V` logit tape.
* **LayerNorm / RMSNorm, GroupNorm & softmax:** collapse backward graphs into a
  single pass.
* **Exact structural adjoints:** repeated gathers (`X[idx[i]]`) and partial
  slices emit [`IndexScatter`](ir-reference.md#parakeet.syntax.ir.IndexScatter)
  adjoints; nonlinear [`IndexWavefront`](ir-reference.md#parakeet.syntax.ir.IndexWavefront)
  recurrences use $O(\sqrt{T})$ hyperplane checkpointing.
* **`@par.checkpoint`:** decorate any helper block to recompute its forward
  intermediates during reverse AD instead of storing them.

!!! note "5-op value-level SSA AD architecture"
    All public AD APIs ([`par.grad`](api.md#parakeet.grad), [`par.value_and_grad`](api.md#parakeet.value_and_grad), [`par.vjp`](api.md#parakeet.vjp), [`par.jvp`](api.md#parakeet.jvp), [`par.hvp`](api.md#parakeet.hvp), [`par.jacfwd`](api.md#parakeet.jacfwd), [`par.jacrev`](api.md#parakeet.jacrev), [`par.hessian`](api.md#parakeet.hessian), and PyTorch `vjp_split`) run natively on the 5-op value-level SSA IR (`parakeet/ssa/`):

    * Dominating pure [`Map`](ir-reference.md#parakeet.ssa.ir.Map) intermediates whose element count exceeds their producers are rematerialized from compact summaries before [`IndexTile`](ir-reference.md#parakeet.syntax.ir.IndexTile) scheduling.
    * Post-AD monoidal tile fusion tiles both forward and backward passes (including zero-$O(T^2)$ attention VJP, JVP, and HVP).
    * Late `bufferize` preserves copy-on-write safety whenever a saved AD primal remains live past an in-place mutation ([`SetItem`](ir-reference.md#parakeet.ssa.ir.SetItem) / [`SetSlice`](ir-reference.md#parakeet.ssa.ir.SetSlice)).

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

Parakeet never silently drops gradients. Pure-integer `for ... range` loops
with `break` or `continue` (no differentiated floating-point loop carries)
differentiate cleanly through `par.grad`, `par.value_and_grad`, and `par.jvp`.
In-place overwrites of tensors still required by an earlier backward rule,
unsupported ops (`np.cumprod`, `np.convolve`, arbitrary indexed overwrites
`out[idx] = v`), or `break`/`continue` over differentiated state raise a
source-located `UnsupportedError` at compile time.

---

**Next:** [Backends, GPUs & VRAM streaming](backends.md) explains how the same
compiled forward and backward IR executes across multi-core CPU, Apple Metal,
and NVIDIA CUDA.
