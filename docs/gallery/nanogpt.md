# Train nanoGPT in Parakeet

This character-level GPT predicts the next character in a passage using a
lower-triangular causal mask. Below are **two complete Parakeet
implementations** — plus direct native **`par.jit(torch.nn.Module)`** execution
of the exact same PyTorch model:

1. **Pure-NumPy objects with `par.nn` and `par.optim`**
   ([`examples/nanogpt.py`](https://github.com/iskandr/parakeet/blob/master/examples/nanogpt.py)):
   a standard Python class inheriting from `par.nn.Module` with
   `par.nn.TransformerBlock`, `par.nn.cross_entropy`, `par.optim.Adam`, and
   `par.Vocab.from_text`.
2. **Minimalist functional from scratch**
   ([`examples/nanogpt_functional.py`](https://github.com/iskandr/parakeet/blob/master/examples/nanogpt_functional.py)):
   plain dicts and tuples of NumPy arrays with every layer written inline in raw
   NumPy.
3. **Native PyTorch module (`par.jit(torch_model)`)**:
   pass an unmodified `torch.nn.Module` GPT directly to [`par.jit`](../api.md#parakeet.jit) (see
   [PyTorch & autograd](../pytorch.md) and
   [`benchmarks/nanogpt_bench.py`](https://github.com/iskandr/parakeet/blob/master/benchmarks/nanogpt_bench.py)).

Run either standalone example from a checkout:

```bash
python -m examples.nanogpt
python -m examples.nanogpt_functional
```

---

## Why deep Transformers compile in $O(1)$ time & IR size

Two architectural features keep deep nanoGPT models fast to compile and fast to
run:

* **Homogeneous repeated-block outlining ([`CallSub`](../ir-reference.md#parakeet.syntax.ir.CallSub)):** an `L`-layer
  Transformer elaborates to `L` structurally identical forward blocks and `L`
  identical reverse-mode VJP blocks. Parakeet's `outline_repeated_blocks` pass
  automatically outlines each equivalence class into a single shared `CallSub`
  sub-function before optimization, so middle-end passes, lowering, C
  compilation, and CUDA kernel generation scale **$O(1)$ in model depth
  `L`** (whether `L=4` or `L=24`+) rather than $O(L)$.
* **Automatic algebraic optimization:** because every layer in `par.nn` is
  plain NumPy under the hood, Parakeet automatically triggers monoidal
  FlashAttention tiling (`flash_monoid`), Cut Cross-Entropy (`monoid_lse`),
  algebraic rematerialization (`flash_monoid_bwd` / `cce_bwd`), `cublasLt` /
  TF32 WMMA contractions, and **Concurrent CUDA Graph DAGs** for resident
  training steps.

---

## Model definition

=== "With `par.nn` and `par.optim`"

    ```python
    --8<-- "examples/nanogpt.py:gpt_model"
    ```

=== "Minimalist functional from scratch"

    ```python
    --8<-- "examples/nanogpt_functional.py:gpt_functional_primitives"

    --8<-- "examples/nanogpt_functional.py:gpt_functional_loss"
    ```

---

## Tokenization and training loop

`par.Vocab.from_text(TEXT)` builds a 256-entry lookup table and encodes text
into `int64` token IDs:

```python
--8<-- "examples/nanogpt.py:gpt_train"
```

### Fusing forward, backward, and Adam on GPU

Wrap `par.value_and_grad(loss)` and `par.optim.adam_step` in one `@par.jit`
function and keep `(model, m, v)` resident with [`par.to_device`](../api.md#parakeet.to_device):

```python
m, v = par.optim.adam_init(model)
model, m, v = (par.to_device(x, backend="cuda") for x in (model, m, v))


@par.jit(backend="cuda", tensor_cores=True)
def train_step(model, m, v, step, tokens, targets):
  value, grads = loss_and_grad(model, tokens, targets)
  model, m, v = par.optim.adam_step(model, grads, m, v, step, lr=3e-3)
  return value, model, m, v
```

The entire step — forward pass, rematerialized backward pass, and horizontally
batched Adam parameter updates — captures into a single zero-round-trip CUDA
Graph DAG. See [nanoGPT benchmarks](../release-benchmarks.md#end-to-end-nanogpt-training-nvidia-a100)
for A100 and 32-core CPU timings against PyTorch (`eager`, `torch.compile`) and
JAX.
