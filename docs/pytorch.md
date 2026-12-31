# PyTorch

Parakeet's PyTorch adapter compiles `torch.nn.Module` trees and functional
tensor code on CPU and CUDA. The execution backend is inferred from the input
tensor's device: CPU tensors borrow NumPy buffers, CUDA tensors borrow device
pointers directly on PyTorch's active stream, and reverse-mode gradients integrate
with `torch.autograd`.

---

## Compiling a `torch.nn.Module`

Pass a `torch.nn.Module` to `par.jit(model)`. Parakeet stages `forward()`
against the module's parameters and buffers, compiles both the forward pass and
its VJP, and connects the backward pass to `torch.autograd` so standard losses
and optimizers (`AdamW`, `SGD`, gradient clipping) run unchanged:

```python
import torch
import torch.nn as nn
import parakeet as par


class TransformerMLP(nn.Module):
  def __init__(self, width: int, hidden: int):
    super().__init__()
    self.norm = nn.RMSNorm(width)
    self.layers = nn.ModuleDict({
      "up": nn.Linear(width, hidden),
      "down": nn.Linear(hidden, width),
    })

  def forward(self, x, scale=1.0):
    h = torch.nn.functional.silu(self.layers["up"](self.norm(x)))
    return x + scale * self.layers["down"](h)


model = TransformerMLP(256, 1024)
compiled = par.jit(model)  # runs on CPU or CUDA based on model/x device
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

x = torch.randn(32, 128, 256)
loss = compiled(x, scale=0.5).square().mean()
loss.backward()            # compiled VJP populates model.parameters().grad
opt.step()
```

### Supported modules, containers, and arguments

| Category | Supported in `par.jit(model)` |
|---|---|
| Standard layers | `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.RMSNorm`, `nn.GroupNorm`, `nn.Conv1d` (`groups=1`, `padding_mode="zeros"`), `nn.Conv2d` (`groups=1`, `padding_mode="zeros"`), `nn.ReLU`, `nn.GELU`, `nn.SiLU`, `nn.Tanh`, `nn.Sigmoid`, `nn.Dropout` (eval or deterministic `p=0`/`p=1`) |
| Containers | `nn.Sequential`, `nn.ModuleList`, `nn.ModuleDict`, `nn.ParameterList`, `nn.ParameterDict`, custom `nn.Module` subclasses |
| Tied weights | If the same `nn.Parameter` appears multiple times (e.g. token embedding and LM head), autograd accumulates all adjoints into the original parameter |
| Arguments & kwargs | Positional and keyword `torch.Tensor` inputs plus static non-tensor values (`None`, `bool`, `int`, `float`, `str`, or tuples of static values) |
| Repeated blocks | Stacked homogeneous blocks outline into shared [`CallSub`](ir-reference.md#parakeet.syntax.ir.CallSub) sub-functions so IR size and compile time scale $O(1)$ in depth `L` |
| Debug fallback | Pass `_backend="python"` to run eager PyTorch |

### Unsupported constructs

`UnsupportedError` is raised at compile time for:

* Forward/backward hooks (`register_forward_hook`, global hooks) or cyclic module graphs.
* Instance-level `model.forward = ...` overrides.
* Stochastic `Dropout` during training (`training=True` with `0 < p < 1`).
* In-place parameter mutation inside `forward()` or mixed-dtype tensor arithmetic without an explicit cast.
* Sparse, quantized, or unresolved conjugate/negative-bit tensors.

---

## Zero-copy CUDA pointer borrowing and streams

Parakeet exchanges tensors with PyTorch without copying data or synchronizing
the host:

* **`parakeet.torch.from_torch(tensor)`:** borrows dense CPU tensors via NumPy
  and borrows dense CUDA tensors directly via **`tensor.data_ptr()`**
  (`TorchCudaBuffer.borrow_ptr`), keeping the PyTorch tensor alive as owner.
* **`parakeet.torch.to_torch(value)`:** exports CUDA [`DeviceArray`](api.md#parakeet.DeviceArray)s back to
  PyTorch zero-copy via DLPack (`torch.utils.dlpack.from_dlpack`, including
  `bfloat16` bit-views) and CPU arrays via `torch.from_numpy`.
* **`parakeet.torch.torch_stream()`:** wraps `torch.cuda.current_stream()` in a
  cached CuPy `ExternalStream` so compiled kernels, `cublasLt` calls, and CUDA
  Graph replays run directly on PyTorch's active stream.
* **`par.from_dlpack(x)`:** public DLPack import helper for any CPU or CUDA
  array implementing `__dlpack__`.

Supported dtypes across the PyTorch boundary: `float16`, `bfloat16` (via
`ml_dtypes`), `float32`, `float64`, `bool`, `uint8`, `int8`, `int16`, `int32`,
`int64`.

---

## 3. Custom autograd ops with `@par.torch_op` {#custom-autograd-ops-with-partorch_op}

To embed a pure Parakeet / NumPy kernel (such as a custom pairwise fold,
segmented log-sum-exp, or wavefront DP) directly inside a PyTorch model,
decorate it with [`@par.torch_op`](api.md#parakeet.torch.torch_op):

```python
import numpy as np
import torch
import parakeet as par


@par.torch_op
def gated_gather(table, row_ids, weight):
  return np.tanh(table[row_ids] * weight)


table = torch.randn(1024, 64, device="cuda", requires_grad=True)
row_ids = torch.randint(0, 1024, (128,), device="cuda")
weight = torch.randn(64, device="cuda", requires_grad=True)

loss = gated_gather(table, row_ids, weight).sum()
loss.backward()
```

* Accepts positional `torch.Tensor` inputs on one CPU or CUDA device (including
  non-differentiable integer index tensors) and returns a tensor or flat tuple
  of tensors.
* Compiles both the forward function and its first-order vector-Jacobian
  product (`once_differentiable`).
* Under `torch.autocast`, `float16` and `bfloat16` inputs automatically compute
  in `float32`.
* Inputs must be read-only inside the kernel (`UnsupportedError` if mutated).

---

## 4. Direct inference & `parakeet.torch` functional ops

For inference functions taking detached PyTorch tensors (or inside `with
torch.no_grad():`), `@par.jit` can also compile functions that call `torch.*`
and `torch.nn.functional.*` directly and return PyTorch tensors:

```python
@par.jit
def score_fn(q, k, v):
  return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

with torch.no_grad():
  out = score_fn(q_cuda, k_cuda, v_cuda)  # returns a CUDA torch.Tensor
```

### Supported `torch.*` and `torch.nn.functional.*` operations

| Group | Operations |
|---|---|
| **Arithmetic & math** | `+`, `-`, `*`, `/`, `**`, unary `-`, `@`, `add`, `sub`, `mul`, `matmul`, `einsum`, `clamp`, `where`, `rsqrt`, `abs`, `sqrt`, `exp`, `expm1`, `log`, `log1p`, `sin`, `cos`, `floor`, `ceil`, `isnan`, `isfinite` |
| **Shape & views** | `reshape`, `view`, `transpose`, `permute`, `T`, `unsqueeze`, `squeeze`, `flatten`, `expand`, `clone`, `contiguous`, `stack`, `cat`, `chunk`, `split`, `tril`, `triu`, `masked_fill`, `detach`, `.float()`, `.double()`, `.half()` |
| **Reductions** | `sum`, `mean`, `var`, `std`, `prod`, `amax`, `amin`, `argmax`, `argmin`, `any`, `all` |
| **`torch.nn.functional`** | `linear`, `embedding`, `layer_norm`, `rms_norm`, `group_norm`, `conv1d`, `conv2d`, `relu`, `gelu` (`approximate="none"` or `"tanh"`), `silu`, `sigmoid`, `tanh`, `softmax`, `log_softmax`, `dropout`, `cross_entropy`, `scaled_dot_product_attention` |

---

**See also:** [Train nanoGPT](gallery/nanogpt.md) · [Automatic differentiation](autodiff.md) · [Backends & CUDA Graph DAGs](backends.md)
