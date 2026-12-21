"""Cross-framework nanoGPT training benchmark.

Compares multiple Parakeet implementations against PyTorch and JAX on identical
float32 weights and batches, checking exact loss agreement before timing:

Parakeet implementations (idiomatic styles only):
  - ``parakeet_batched_fp32`` / ``parakeet_batched_tf32``:
      4D batched ``(B, H, T, D)`` pure-NumPy attention with Adam compiled inside
      ``@par.jit`` so each step executes with zero host round-trips.
  - ``parakeet_nn_module_fp32`` / ``parakeet_nn_module_tf32``:
      Idiomatic ``par.nn`` module style from ``examples/nanogpt.py``.
  - ``parakeet_mapped_fp32`` / ``parakeet_mapped_tf32``:
      Per-sequence ``par.map`` over single-sequence attention with compiled Adam.
  - ``parakeet_host_adam_fp32``:
      Compiled ``value_and_grad`` paired with a plain Python Adam loop, showing
      the effect of leaving the optimizer outside the compiled step.

Baselines:
  - ``torch_eager_fp32``, ``torch_compile_fp32``, ``torch_compile_tf32``:
      Explicit matmul + masked softmax attention in an ``nn.Module``.
  - ``torch_sdpa_compile_tf32``:
      Same ``nn.Module`` using ``F.scaled_dot_product_attention(..., is_causal=True)``.
  - ``jax_jit_fp32``, ``jax_jit_tf32``:
      Compiled ``jax.value_and_grad`` + pytree Adam update.

Run directly::

    python -m benchmarks.nanogpt_bench --device cuda --steps 20
    python -m benchmarks.nanogpt_bench --device cpu --configs small --steps 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import parakeet as par
from benchmarks.training_parity import compare_step, first_step, named_arrays


@dataclass(frozen=True)
class GPTConfig:
  name: str
  batch: int
  context: int
  width: int
  heads: int
  layers: int
  vocab: int = 65


DEFAULT_CONFIGS: dict[str, GPTConfig] = {
  "small": GPTConfig("small_B16_T64_C128_L2", batch=16, context=64, width=128, heads=4, layers=2),
  "medium": GPTConfig("med_B32_T128_C256_L4", batch=32, context=128, width=256, heads=4, layers=4),
  "large": GPTConfig("large_B32_T256_C384_L6", batch=32, context=256, width=384, heads=6, layers=6),
}


@dataclass
class LayerNorm:
  gain: np.ndarray
  bias: np.ndarray

  def __call__(self, x):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * self.gain + self.bias


@dataclass
class Block:
  ln1: LayerNorm
  wq: np.ndarray
  wk: np.ndarray
  wv: np.ndarray
  wo: np.ndarray
  ln2: LayerNorm
  w1: np.ndarray
  b1: np.ndarray
  w2: np.ndarray
  b2: np.ndarray

  def attention_batched(self, x, causal, n_head):
    batch, seq, width = x.shape
    head_dim = width // n_head
    q = (x @ self.wq).reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
    k = (x @ self.wk).reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
    v = (x @ self.wv).reshape((batch, seq, n_head, head_dim)).transpose((0, 2, 1, 3))
    scale = np.float32(head_dim**-0.5)
    scores = (q @ k.transpose((0, 1, 3, 2))) * scale
    masked = np.where(causal, scores, -1e9)
    shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
    weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
    out = (weights @ v).transpose((0, 2, 1, 3)).reshape((batch, seq, width))
    return out @ self.wo

  def attention_sequence(self, x, causal, n_head):
    seq, width = x.shape
    head_dim = width // n_head
    q = (x @ self.wq).reshape((seq, n_head, head_dim)).transpose((1, 0, 2))
    k = (x @ self.wk).reshape((seq, n_head, head_dim)).transpose((1, 0, 2))
    v = (x @ self.wv).reshape((seq, n_head, head_dim)).transpose((1, 0, 2))
    scale = np.float32(head_dim**-0.5)
    scores = (q @ k.transpose((0, 2, 1))) * scale
    masked = np.where(causal, scores, -1e9)
    shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
    weights = shifted / np.sum(shifted, axis=-1, keepdims=True)
    out = (weights @ v).transpose((1, 0, 2)).reshape((seq, width))
    return out @ self.wo

  def forward_batched(self, x, causal, n_head):
    x = x + self.attention_batched(self.ln1(x), causal, n_head)
    h = np.tanh(self.ln2(x) @ self.w1 + self.b1)
    return x + h @ self.w2 + self.b2

  def forward_sequence(self, x, causal, n_head):
    x = x + self.attention_sequence(self.ln1(x), causal, n_head)
    h = np.tanh(self.ln2(x) @ self.w1 + self.b1)
    return x + h @ self.w2 + self.b2


@dataclass
class NanoGPT:
  wte: np.ndarray
  wpe: np.ndarray
  blocks: tuple[Block, ...]
  ln_f: LayerNorm
  head: np.ndarray


def init_gpt(cfg: GPTConfig, seed: int = 0) -> NanoGPT:
  rng = np.random.default_rng(seed)

  def weight(*shape):
    return rng.normal(0.0, 0.02, shape).astype(np.float32)

  def norm():
    return LayerNorm(np.ones(cfg.width, dtype=np.float32), np.zeros(cfg.width, dtype=np.float32))

  def make_block():
    return Block(
      ln1=norm(),
      wq=weight(cfg.width, cfg.width),
      wk=weight(cfg.width, cfg.width),
      wv=weight(cfg.width, cfg.width),
      wo=weight(cfg.width, cfg.width),
      ln2=norm(),
      w1=weight(cfg.width, 4 * cfg.width),
      b1=np.zeros(4 * cfg.width, dtype=np.float32),
      w2=weight(4 * cfg.width, cfg.width),
      b2=np.zeros(cfg.width, dtype=np.float32),
    )

  return NanoGPT(
    wte=weight(cfg.vocab, cfg.width),
    wpe=weight(cfg.context, cfg.width),
    blocks=tuple(make_block() for _ in range(cfg.layers)),
    ln_f=norm(),
    head=weight(cfg.width, cfg.vocab),
  )


# ---------------------------------------------------------------------------
# Parakeet implementations
# ---------------------------------------------------------------------------


def _cross_entropy(logits, targets):
  shifted = logits - np.max(logits, axis=1, keepdims=True)
  log_denom = np.log(np.sum(np.exp(shifted), axis=1))
  picked = shifted[np.arange(logits.shape[0]), targets]
  return -np.mean(picked - log_denom)


def loss_batched(model: NanoGPT, tokens, targets, causal, n_head):
  batch, seq = tokens.shape
  width = model.wte.shape[1]
  x = model.wte[tokens.reshape((batch * seq,))].reshape((batch, seq, width)) + model.wpe[:seq]
  for blk in model.blocks:
    x = blk.forward_batched(x, causal, n_head)
  logits = model.ln_f(x) @ model.head
  return _cross_entropy(logits.reshape((batch * seq, logits.shape[-1])), targets.reshape((batch * seq,)))


def loss_mapped(model: NanoGPT, tokens, targets, causal, n_head):
  def sequence_loss(tok_row, tgt_row):
    x = model.wte[tok_row] + model.wpe[: len(tok_row)]
    for blk in model.blocks:
      x = blk.forward_sequence(x, causal, n_head)
    logits = model.ln_f(x) @ model.head
    return _cross_entropy(logits, tgt_row)

  return np.mean(par.map(sequence_loss, tokens, targets))


_vg_batched = par.value_and_grad(loss_batched)
_vg_mapped = par.value_and_grad(loss_mapped)


def _init_nn_module_from(cfg: GPTConfig, initial: NanoGPT):
  from examples.nanogpt import NanoGPT as NNModuleGPT

  mod = NNModuleGPT(cfg.vocab, cfg.context, cfg.width, cfg.layers, heads=cfg.heads, dtype=np.float32)
  mod.wte.weight = initial.wte.copy()
  mod.wpe.weight = initial.wpe.copy()
  for dst, src in zip(mod.blocks, initial.blocks):
    dst.ln1.gain = src.ln1.gain.copy()
    dst.ln1.bias = src.ln1.bias.copy()
    dst.attn.wq.weight = src.wq.copy()
    dst.attn.wk.weight = src.wk.copy()
    dst.attn.wv.weight = src.wv.copy()
    dst.attn.wo.weight = src.wo.copy()
    dst.ln2.gain = src.ln2.gain.copy()
    dst.ln2.bias = src.ln2.bias.copy()
    dst.mlp.fc1.weight = src.w1.copy()
    dst.mlp.fc1.bias = src.b1.copy()
    dst.mlp.fc2.weight = src.w2.copy()
    dst.mlp.fc2.bias = src.b2.copy()
  mod.ln_f.gain = initial.ln_f.gain.copy()
  mod.ln_f.bias = initial.ln_f.bias.copy()
  mod.head.weight = initial.head.copy()
  return mod


def _loss_nn_module(model, tokens, targets, causal):
  return par.nn.cross_entropy(model(tokens, mask=causal), targets)


_vg_nn_module = par.value_and_grad(_loss_nn_module)


@par.jit
def step_nn_module_compiled(model, m, v, step, tokens, targets, causal, lr=3e-3, b1=0.9, b2=0.99):
  loss_val, grads = _vg_nn_module(model, tokens, targets, causal)
  model, m, v = par.optim.adam_step(model, grads, m, v, step, lr=lr, b1=b1, b2=b2)
  return loss_val, model, m, v


@par.jit
def step_batched_compiled(model, m, v, step, tokens, targets, causal, n_head, lr=3e-3, b1=0.9, b2=0.99):
  loss_val, grads = _vg_batched(model, tokens, targets, causal, n_head)
  model, m, v = par.optim.adam_step(model, grads, m, v, step, lr=lr, b1=b1, b2=b2)
  return loss_val, model, m, v


@par.jit
def step_mapped_compiled(model, m, v, step, tokens, targets, causal, n_head, lr=3e-3, b1=0.9, b2=0.99):
  loss_val, grads = _vg_mapped(model, tokens, targets, causal, n_head)
  model, m, v = par.optim.adam_step(model, grads, m, v, step, lr=lr, b1=b1, b2=b2)
  return loss_val, model, m, v


def collect_steady_state_samples(
  run_step,
  sync,
  initial_state,
  *,
  steps: int,
  min_warmup: int = 2,
  is_tuning=None,
  max_tuning_steps: int = 16,
  on_first_step=None,
  read_counters=None,
) -> dict:
  """Run step 1 (compile + first sync), fixed warm-up, optional adaptive tuning,
  then collect ``steps`` steady-state timed samples and counter deltas.

  When ``is_tuning`` is ``None`` or returns ``False`` immediately (CPU runs,
  non-adaptive CUDA graphs, or already-settled plans), preserves the exact
  ``1 + min_warmup + steps`` call count with zero extra synchronization.
  """
  with par.measure_compilation() as compilation:
    t_compile = time.perf_counter()
    loss0, *state = run_step(1, *initial_state)
    sync()
    compile_s = time.perf_counter() - t_compile
  if on_first_step is not None:
    on_first_step(loss0, state)

  loss_end = loss0
  next_step = 2
  for _ in range(min_warmup):
    loss_end, *state = run_step(next_step, *state)
    next_step += 1

  tuning_steps = 0
  if is_tuning is not None:
    while tuning_steps < max_tuning_steps and is_tuning():
      loss_end, *state = run_step(next_step, *state)
      next_step += 1
      tuning_steps += 1
  sync()

  counters_before = read_counters() if read_counters is not None else None
  sample_start_step = next_step
  times_ms: list[float] = []
  for _ in range(steps):
    t0 = time.perf_counter()
    loss_end, *state = run_step(next_step, *state)
    sync()
    times_ms.append((time.perf_counter() - t0) * 1e3)
    next_step += 1
  counters_after = read_counters() if read_counters is not None else None

  return {
    "times_ms": times_ms,
    "first_call_compilation": compilation,
    "compile_s": compile_s,
    "loss0": loss0,
    "loss_end": loss_end,
    "state": tuple(state),
    "next_step": next_step,
    "warmup_steps": min_warmup,
    "tuning_steps": tuning_steps,
    "sample_start_step": sample_start_step,
    "sample_end_step": next_step - 1,
    "counters_before": counters_before,
    "counters_after": counters_after,
  }


def _cuda_probe_state(dev) -> int:
  """Return adaptive CUDA Graph probe state (0..2=tuning, 3=graph, 4=stream, -1=n/a)."""
  native = getattr(dev, "_native", None)
  if native is None:
    return -1
  fn = getattr(native.lib, "parakeet_cu_get_graph_probe_state", None)
  if fn is None:
    return -1
  return int(fn())


def _summarize_times(times_ms: list[float], compile_s: float, loss0: float, loss_end: float) -> dict:
  arr = np.asarray(times_ms, dtype=np.float64)
  q25, q75 = np.percentile(arr, [25, 75])
  return {
    "compile_s": round(compile_s, 3),
    "median_ms": round(float(statistics.median(times_ms)), 3),
    "iqr_ms": round(float(q75 - q25), 3),
    "samples_ms": [round(t, 3) for t in times_ms],
    "loss0": round(float(loss0), 5),
    "loss_end": round(float(loss_end), 5),
  }


def bench_parakeet(
  cfg: GPTConfig,
  initial: NanoGPT,
  tokens: np.ndarray,
  targets: np.ndarray,
  causal: np.ndarray,
  *,
  variant: str = "batched",
  backend: str = "cuda",
  tensor_cores: bool = False,
  cuda_compiler: str = "nvrtc",
  trace_path: Path | None = None,
  steps: int = 20,
) -> dict:
  def sync():
    return None

  if backend == "cuda":
    import cupy

    sync = cupy.cuda.Stream.null.synchronize

  opts = dict(
    backend=backend,
    device_threshold=1,
    device_fallback="error",
    verify=False,
    tensor_cores=tensor_cores,
    cuda_compiler=cuda_compiler,
  )
  with par.options(**opts):
    if variant == "nn_module":
      model = _init_nn_module_from(cfg, initial)
    else:
      model = par.tree_map(np.copy, initial)
    m, v = par.optim.adam_init(model)
    tok, tgt, cas = tokens, targets, causal

    if backend == "cuda" and variant != "host_adam":
      model, m, v, tok, tgt, cas = (par.to_device(x, backend="cuda") for x in (model, m, v, tokens, targets, causal))

    step_fn_map = {
      "batched": step_batched_compiled,
      "nn_module": step_nn_module_compiled,
      "mapped": step_mapped_compiled,
    }
    step_fn = step_fn_map.get(variant)
    before_spec_ids = {id(s) for s in step_fn.specializations} if step_fn is not None else set()

    def build_call_args(step_idx, cur_model, cur_m, cur_v):
      if variant in ("batched", "mapped"):
        return (cur_model, cur_m, cur_v, step_idx, tok, tgt, cas, cfg.heads)
      if variant == "nn_module":
        return (cur_model, cur_m, cur_v, step_idx, tok, tgt, cas)
      return ()

    if variant in step_fn_map:

      def run_step(step_idx, cur_model, cur_m, cur_v):
        return step_fn(*build_call_args(step_idx, cur_model, cur_m, cur_v))
    elif variant == "host_adam":

      def run_step(step_idx, cur_model, cur_m, cur_v):
        lv, grads = _vg_batched(cur_model, tok, tgt, cas, cfg.heads)
        cur_model, cur_m, cur_v = par.optim.adam_step(cur_model, grads, cur_m, cur_v, step_idx)
        return lv, cur_model, cur_m, cur_v
    else:
      raise ValueError(f"unknown Parakeet variant: {variant}")

    def audit_tree(tree):
      if variant == "nn_module":
        return _model_to_pytree(_nn_module_weights(tree))
      return _model_to_pytree(tree)

    snapshot = None

    def _capture_first_step(_loss0, st):
      nonlocal snapshot
      # Adam starts from zero moments. m1 / (1 - beta1) is the actual gradient
      # consumed in the timed update, including compiler transformations.
      snapshot = first_step(_model_to_pytree(initial), audit_tree(st[0]), audit_tree(st[1]), gradient_scale=0.1)

    dev = par.api.get_backend("cuda").device() if backend == "cuda" else None

    def _is_tuning() -> bool:
      if dev is None or variant == "host_adam":
        return False
      return _cuda_probe_state(dev) in (0, 1, 2)

    def _read_counters():
      if dev is None:
        return None
      return (dev.uploads, dev.downloads, dev.launches, dev.vendor_calls, dev.lt_calls, dev.graph_launches)

    sampled = collect_steady_state_samples(
      run_step,
      sync,
      (model, m, v),
      steps=steps,
      min_warmup=2,
      is_tuning=_is_tuning if (dev is not None and variant != "host_adam") else None,
      on_first_step=_capture_first_step,
      read_counters=_read_counters if dev is not None else None,
    )
    times_ms = sampled["times_ms"]
    compile_s = sampled["compile_s"]
    loss0 = sampled["loss0"]
    loss_end = sampled["loss_end"]
    model, m, v = sampled["state"]
    next_step = sampled["next_step"]
    before = sampled["counters_before"]
    after = sampled["counters_after"]

    out = _summarize_times(times_ms, compile_s, float(loss0), float(loss_end))
    out["first_call_compilation"] = sampled["first_call_compilation"]
    out["warmup_steps"] = sampled["warmup_steps"]
    out["tuning_steps"] = sampled["tuning_steps"]
    out["sample_window"] = [sampled["sample_start_step"], sampled["sample_end_step"]]
    if dev is not None:
      pstate = _cuda_probe_state(dev)
      if pstate == 3:
        out["graph_mode"] = "graph"
      elif pstate == 4:
        out["graph_mode"] = "stream"
    if step_fn is not None:
      matched_spec, _, _ = step_fn._prepare(build_call_args(next_step, model, m, v), {}, backend)
      cache_reused = id(matched_spec) in before_spec_ids
      out["compile_cache_reused"] = cache_reused
      out["warm_reuse"] = cache_reused
      out["cold_compile_s"] = None if cache_reused else round(compile_s, 3)
      out["specialization_id"] = id(matched_spec)
      out["specialization_key"] = repr(matched_spec.type_key)
      out["specialization_backend"] = matched_spec.backend.name
      phases = getattr(matched_spec, "compile_phases_ms", None)
      if phases:
        out["compile_phases_ms"] = dict(phases)
    if dev is not None and before is not None and after is not None:
      u0, d0, l0, vendor_start, lt_start, gl_start = before
      u1, d1, l1, vendor_end, lt_end, gl_end = after
      out["uploads_per_step"] = round((u1 - u0) / steps, 2)
      out["downloads_per_step"] = round((d1 - d0) / steps, 2)
      out["launches_per_step"] = round((l1 - l0) / steps, 1)
      out["graph_launches_per_step"] = round((gl_end - gl_start) / steps, 2)
      drv = dev.driver
      out["cuda_compiler"] = cuda_compiler
      out["ptx_kernels"] = getattr(drv, "ptx_compiled_count", 0)
      out["nvrtc_kernels"] = getattr(drv, "nvrtc_compiled_count", 0)
      out["nvcc_kernels"] = getattr(drv, "nvcc_compiled_count", 0)
      lt_measured = lt_end - lt_start
      vendor_calls = vendor_end - vendor_start
      if vendor_calls or trace_path is not None:
        import torch

        out["vendor_calls_per_step"] = vendor_calls / steps
        out["cublas_lt_calls_per_step"] = lt_measured / steps
        out["generated_kernel_launches_per_step"] = out["launches_per_step"]
        with torch.profiler.profile(
          activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
          run_step(next_step, model, m, v)
          sync()
        if trace_path is not None:
          prof.export_chrome_trace(str(trace_path))
        kernels = [
          e
          for e in prof.events()
          if e.device_type == torch.autograd.DeviceType.CUDA
          and e.name != "[memory]"
          and not e.name.startswith(("Memcpy", "Memset"))
        ]
        if not kernels:
          raise AssertionError("CUPTI saw no training kernels")
        out["launches_per_step"] = len(kernels)
        out["launch_count_source"] = "CUPTI on a separate warmed step, including vendor kernels"
      if out["launches_per_step"] <= 0:
        raise AssertionError("CUDA training produced no device launches")
    out["_step"] = snapshot
    return out


# ---------------------------------------------------------------------------
# PyTorch baselines
# ---------------------------------------------------------------------------


def torch_model(cfg, initial, device, *, use_sdpa):
  """Build the native module shared by eager, torch.compile and Parakeet benchmarks."""
  import torch
  import torch.nn as nn
  import torch.nn.functional as F

  def as_param(arr):
    return nn.Parameter(torch.tensor(arr, device=device, dtype=torch.float32))

  class TorchLayerNorm(nn.Module):
    def __init__(self, src: LayerNorm):
      super().__init__()
      self.gain = as_param(src.gain)
      self.bias = as_param(src.bias)

    def forward(self, x):
      mu = x.mean(dim=-1, keepdim=True)
      var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
      return (x - mu) / torch.sqrt(var + 1e-5) * self.gain + self.bias

  class TorchBlock(nn.Module):
    def __init__(self, src: Block):
      super().__init__()
      self.ln1 = TorchLayerNorm(src.ln1)
      self.heads = cfg.heads
      self.use_sdpa = use_sdpa
      self.wq = as_param(src.wq)
      self.wk = as_param(src.wk)
      self.wv = as_param(src.wv)
      self.wo = as_param(src.wo)
      self.ln2 = TorchLayerNorm(src.ln2)
      self.w1 = as_param(src.w1)
      self.b1 = as_param(src.b1)
      self.w2 = as_param(src.w2)
      self.b2 = as_param(src.b2)

    def forward(self, x, mask):
      batch, seq, width = x.shape
      head_dim = width // self.heads
      nx = self.ln1(x)
      q = (nx @ self.wq).reshape(batch, seq, self.heads, head_dim).transpose(1, 2)
      k = (nx @ self.wk).reshape(batch, seq, self.heads, head_dim).transpose(1, 2)
      v = (nx @ self.wv).reshape(batch, seq, self.heads, head_dim).transpose(1, 2)
      if self.use_sdpa:
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
      else:
        scores = (q @ k.transpose(-2, -1)) * (head_dim**-0.5)
        scores = torch.where(mask, scores, -1e9)
        ctx = torch.softmax(scores, dim=-1) @ v
      x = x + ctx.transpose(1, 2).contiguous().reshape(batch, seq, width) @ self.wo
      h = torch.tanh(self.ln2(x) @ self.w1 + self.b1)
      return x + h @ self.w2 + self.b2

  class TorchNanoGPT(nn.Module):
    def __init__(self, src: NanoGPT):
      super().__init__()
      self.vocab = cfg.vocab
      self.wte = as_param(src.wte)
      self.wpe = as_param(src.wpe)
      self.blocks = nn.ModuleList([TorchBlock(b) for b in src.blocks])
      self.ln_f = TorchLayerNorm(src.ln_f)
      self.head = as_param(src.head)

    def forward(self, tok, tgt, mask):
      x = self.wte[tok] + self.wpe
      for blk in self.blocks:
        x = blk(x, mask)
      logits = self.ln_f(x) @ self.head
      return F.cross_entropy(logits.reshape(-1, self.vocab), tgt.reshape(-1))

  return TorchNanoGPT(initial)


def bench_torch(
  cfg: GPTConfig,
  initial: NanoGPT,
  tokens: np.ndarray,
  targets: np.ndarray,
  causal: np.ndarray,
  *,
  device_name: str = "cuda",
  compiled: bool = False,
  tf32: bool = False,
  use_sdpa: bool = False,
  steps: int = 20,
) -> dict:
  import torch

  if device_name == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")

  device = torch.device(device_name)
  sync = torch.cuda.synchronize if device_name == "cuda" else (lambda: None)

  model = torch_model(cfg, initial, device, use_sdpa=use_sdpa)
  tok = torch.tensor(tokens, device=device, dtype=torch.long)
  tgt = torch.tensor(targets, device=device, dtype=torch.long)
  mask = torch.tensor(causal, device=device, dtype=torch.bool)
  opt = torch.optim.Adam(model.parameters(), lr=3e-3, betas=(0.9, 0.99), eps=1e-8)

  if compiled:
    # Each arm constructs an independently configured module. A previous arm's
    # Dynamo guards can otherwise exhaust its compile limit and run the last arm eagerly.
    torch.compiler.reset()
    forward_fn = torch.compile(model, fullgraph=True)
  else:
    forward_fn = model

  def one_step():
    opt.zero_grad(set_to_none=True)
    lv = forward_fn(tok, tgt, mask)
    lv.backward()
    opt.step()
    return lv

  sync()
  t_compile = time.perf_counter()
  loss0 = float(one_step().item())
  sync()
  compile_s = time.perf_counter() - t_compile

  originals = dict(named_arrays(_model_to_pytree(initial)))
  snapshot = {
    name: (p.grad.detach().cpu().numpy().copy(), p.detach().cpu().numpy() - originals[name])
    for name, p in model.named_parameters()
  }

  for _ in range(2):
    loss_end = one_step()
  sync()

  times_ms = []
  for _ in range(steps):
    t0 = time.perf_counter()
    loss_end = one_step()
    sync()
    times_ms.append((time.perf_counter() - t0) * 1e3)

  return dict(_summarize_times(times_ms, compile_s, loss0, float(loss_end.item())), _step=snapshot)


# ---------------------------------------------------------------------------
# JAX baselines
# ---------------------------------------------------------------------------


def _nn_module_weights(model):
  return NanoGPT(
    model.wte.weight,
    model.wpe.weight,
    tuple(
      Block(
        b.ln1,
        b.attn.wq.weight,
        b.attn.wk.weight,
        b.attn.wv.weight,
        b.attn.wo.weight,
        b.ln2,
        b.mlp.fc1.weight,
        b.mlp.fc1.bias,
        b.mlp.fc2.weight,
        b.mlp.fc2.bias,
      )
      for b in model.blocks
    ),
    model.ln_f,
    model.head.weight,
  )


def _model_to_pytree(model: NanoGPT) -> dict:
  return {
    "wte": model.wte,
    "wpe": model.wpe,
    "ln_f": {"gain": model.ln_f.gain, "bias": model.ln_f.bias},
    "head": model.head,
    "blocks": tuple(
      {
        "ln1": {"gain": b.ln1.gain, "bias": b.ln1.bias},
        "wq": b.wq,
        "wk": b.wk,
        "wv": b.wv,
        "wo": b.wo,
        "ln2": {"gain": b.ln2.gain, "bias": b.ln2.bias},
        "w1": b.w1,
        "b1": b.b1,
        "w2": b.w2,
        "b2": b.b2,
      }
      for b in model.blocks
    ),
  }


def bench_jax(
  cfg: GPTConfig,
  initial: NanoGPT,
  tokens: np.ndarray,
  targets: np.ndarray,
  causal: np.ndarray,
  *,
  tf32: bool = False,
  trace_path: Path | None = None,
  steps: int = 20,
) -> dict:
  import jax
  import jax.numpy as jnp

  jax.config.update("jax_default_matmul_precision", "tensorfloat32" if tf32 else "highest")
  head_dim = cfg.width // cfg.heads
  scale = jnp.float32(head_dim**-0.5)

  def layer_norm(x, params):
    gain, bias = params["gain"], params["bias"]
    mu = jnp.mean(x, axis=2, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=2, keepdims=True)
    return (x - mu) / jnp.sqrt(var + jnp.float32(1e-5)) * gain + bias

  def loss_fn(params, tok, tgt, mask):
    x = params["wte"][tok] + params["wpe"]
    for b in params["blocks"]:
      nx = layer_norm(x, b["ln1"])
      q = (nx @ b["wq"]).reshape(cfg.batch, cfg.context, cfg.heads, head_dim).transpose(0, 2, 1, 3)
      k = (nx @ b["wk"]).reshape(cfg.batch, cfg.context, cfg.heads, head_dim).transpose(0, 2, 1, 3)
      v = (nx @ b["wv"]).reshape(cfg.batch, cfg.context, cfg.heads, head_dim).transpose(0, 2, 1, 3)
      scores = jnp.where(mask, (q @ k.transpose(0, 1, 3, 2)) * scale, jnp.float32(-1e9))
      weights = jax.nn.softmax(scores, axis=-1)
      attn = (weights @ v).transpose(0, 2, 1, 3).reshape(cfg.batch, cfg.context, cfg.width) @ b["wo"]
      x = x + attn
      h = jnp.tanh(layer_norm(x, b["ln2"]) @ b["w1"] + b["b1"])
      x = x + h @ b["w2"] + b["b2"]

    logits = (layer_norm(x, params["ln_f"]) @ params["head"]).reshape(-1, cfg.vocab)
    shifted = logits - jnp.max(logits, axis=1, keepdims=True)
    lse = jnp.log(jnp.sum(jnp.exp(shifted), axis=1))
    picked = shifted[jnp.arange(logits.shape[0]), tgt.reshape(-1)]
    return -jnp.mean(picked - lse)

  def train_step(params, m, v, tok, tgt, mask, step):
    lv, grads = jax.value_and_grad(loss_fn)(params, tok, tgt, mask)
    lr = jnp.float32(3e-3)
    b1 = jnp.float32(0.9)
    b2 = jnp.float32(0.99)
    bc1 = jnp.float32(1.0) - b1**step
    bc2 = jnp.float32(1.0) - b2**step
    m = jax.tree_util.tree_map(lambda mi, g: b1 * mi + (jnp.float32(1.0) - b1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda vi, g: b2 * vi + (jnp.float32(1.0) - b2) * g * g, v, grads)
    params = jax.tree_util.tree_map(
      lambda p, mi, vi: p - (lr * mi / bc1) / (jnp.sqrt(vi / bc2) + jnp.float32(1e-8)),
      params,
      m,
      v,
    )
    return lv, params, m, v

  train_step = jax.jit(train_step)
  pytree = _model_to_pytree(initial)
  params = jax.device_put(pytree)
  m = jax.device_put(jax.tree_util.tree_map(np.zeros_like, pytree))
  v = jax.device_put(jax.tree_util.tree_map(np.zeros_like, pytree))
  tok = jax.device_put(tokens)
  tgt = jax.device_put(targets)
  mask = jax.device_put(causal)

  t_compile = time.perf_counter()
  loss0, params, m, v = train_step(params, m, v, tok, tgt, mask, jnp.int32(1))
  jax.block_until_ready((loss0, params, m, v))
  compile_s = time.perf_counter() - t_compile

  snapshot = first_step(pytree, params, m, gradient_scale=1.0 - np.float32(0.9))

  for s in (2, 3):
    loss_end, params, m, v = train_step(params, m, v, tok, tgt, mask, jnp.int32(s))
  jax.block_until_ready((loss_end, params, m, v))

  times_ms = []
  for s in range(4, 4 + steps):
    t0 = time.perf_counter()
    loss_end, params, m, v = train_step(params, m, v, tok, tgt, mask, jnp.int32(s))
    jax.block_until_ready((loss_end, params, m, v))
    times_ms.append((time.perf_counter() - t0) * 1e3)

  if trace_path is not None:
    import torch

    with torch.profiler.profile(
      activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
      jax.block_until_ready(train_step(params, m, v, tok, tgt, mask, jnp.int32(4 + steps)))
    prof.export_chrome_trace(str(trace_path))

  return dict(_summarize_times(times_ms, compile_s, float(loss0), float(loss_end)), _step=snapshot)


# ---------------------------------------------------------------------------
# Benchmark driver
# ---------------------------------------------------------------------------


def training_inputs(cfg: GPTConfig):
  """Use the same weights and batch for every timed and profiled provider."""
  rng = np.random.default_rng(42)
  initial = init_gpt(cfg, seed=0)
  tokens = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  targets = rng.integers(0, cfg.vocab, size=(cfg.batch, cfg.context), dtype=np.int64)
  causal = np.tril(np.ones((cfg.context, cfg.context), dtype=bool))
  return initial, tokens, targets, causal


def run_benchmark(
  config_names: list[str],
  *,
  device: str = "cuda",
  steps: int = 5,
  include_host_adam: bool = True,
  include_mapped: bool = True,
  compare_cuda_compilers: bool = False,
  paired_training: bool = False,
  reuse_comparators_from: Path | None = None,
) -> dict:
  from benchmarks.harness import parakeet_only_mode

  parakeet_only = parakeet_only_mode()
  reused_configs: dict = {}
  if reuse_comparators_from is not None and reuse_comparators_from.is_file():
    reused_configs = json.loads(reuse_comparators_from.read_text(encoding="utf-8")).get("configs", {})

  parakeet_backend = "cuda" if device == "cuda" else "multicore"
  prof = str(par.target_profile(parakeet_backend))
  print(f"Parakeet TargetProfile ({parakeet_backend}): {prof}", flush=True)
  results = {"device": device, "profile": prof, "steps": steps, "configs": {}}

  for key in config_names:
    cfg = DEFAULT_CONFIGS[key]
    initial, tokens, targets, causal = training_inputs(cfg)

    runners = []
    if device == "cuda" and compare_cuda_compilers:
      import tempfile

      def _fresh_compiler(c, ini, tk, tg, cs, comp, tc):
        from parakeet.backends.cuda import CudaDevice

        prev_cache = par.config.cache_dir
        try:
          with tempfile.TemporaryDirectory() as td:
            par.config.cache_dir = td
            CudaDevice._instance = None
            par.api._backends.pop("cuda", None)
            par.api._tables.pop(step_batched_compiled.fn.__code__, None)
            return bench_parakeet(
              c, ini, tk, tg, cs, variant="batched", backend="cuda", tensor_cores=tc, cuda_compiler=comp, steps=steps
            )
        finally:
          par.config.cache_dir = prev_cache

      for comp in ("ptx", "nvrtc", "nvcc"):
        runners.append(
          (
            f"parakeet_tf32_{comp}",
            lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal, cp=comp: _fresh_compiler(
              c, ini, tk, tg, cs, cp, True
            ),
          )
        )
    else:
      runners.append(
        (
          "parakeet_batched_fp32",
          lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
            c, ini, tk, tg, cs, variant="batched", backend=parakeet_backend, tensor_cores=False, steps=steps
          ),
        )
      )
      runners.append(
        (
          "parakeet_nn_module_fp32",
          lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
            c, ini, tk, tg, cs, variant="nn_module", backend=parakeet_backend, tensor_cores=False, steps=steps
          ),
        )
      )
      if device == "cuda":
        runners.append(
          (
            "parakeet_batched_tf32",
            lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
              c, ini, tk, tg, cs, variant="batched", backend="cuda", tensor_cores=True, steps=steps
            ),
          )
        )
        runners.append(
          (
            "parakeet_nn_module_tf32",
            lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
              c, ini, tk, tg, cs, variant="nn_module", backend="cuda", tensor_cores=True, steps=steps
            ),
          )
        )
      if include_mapped:
        runners.append(
          (
            "parakeet_mapped_fp32",
            lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
              c, ini, tk, tg, cs, variant="mapped", backend=parakeet_backend, tensor_cores=False, steps=steps
            ),
          )
        )
        if device == "cuda":
          runners.append(
            (
              "parakeet_mapped_tf32",
              lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
                c, ini, tk, tg, cs, variant="mapped", backend="cuda", tensor_cores=True, steps=steps
              ),
            )
          )
      if include_host_adam:
        runners.append(
          (
            "parakeet_host_adam_fp32",
            lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_parakeet(
              c, ini, tk, tg, cs, variant="host_adam", backend=parakeet_backend, tensor_cores=False, steps=steps
            ),
          )
        )

    reused_row = reused_configs.get(cfg.name, {}) if compare_cuda_compilers else {}
    skip_external = parakeet_only or bool(reused_row)
    runners.append(
      (
        "torch_eager_fp32",
        lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal, st=(1 if skip_external else steps): bench_torch(
          c, ini, tk, tg, cs, device_name=device, compiled=False, tf32=False, steps=st
        ),
      )
    )
    if not skip_external:
      runners.append(
        (
          "torch_compile_fp32",
          lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_torch(
            c, ini, tk, tg, cs, device_name=device, compiled=True, tf32=False, steps=steps
          ),
        )
      )
      if device == "cuda":
        runners.extend(
          [
            (
              "torch_compile_tf32",
              lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_torch(
                c, ini, tk, tg, cs, device_name="cuda", compiled=True, tf32=True, steps=steps
              ),
            ),
            (
              "torch_sdpa_compile_tf32",
              lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_torch(
                c, ini, tk, tg, cs, device_name="cuda", compiled=True, tf32=True, use_sdpa=True, steps=steps
              ),
            ),
          ]
        )
      runners.append(
        (
          "jax_jit_fp32",
          lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_jax(
            c, ini, tk, tg, cs, tf32=False, steps=steps
          ),
        )
      )
      if device == "cuda":
        runners.append(
          (
            "jax_jit_tf32",
            lambda c=cfg, ini=initial, tk=tokens, tg=targets, cs=causal: bench_jax(
              c, ini, tk, tg, cs, tf32=True, steps=steps
            ),
          )
        )

    print(f"\n=== {cfg.name} ===", flush=True)
    row = {}
    reference = None
    ref_loss0 = None
    # The eager autograd reference runs once, on the same device and batch.
    # All other snapshots are released immediately after checking that arm.
    runners.sort(key=lambda item: item[0] != "torch_eager_fp32")
    candidate_step = None
    if paired_training:
      runners = [pair for pair in runners if pair[0] in ("torch_eager_fp32", "parakeet_batched_tf32", "jax_jit_tf32")]
    for label, fn in runners:
      try:
        res = fn()
        snapshot = res.pop("_step")
        if label == "torch_eager_fp32":
          reference = snapshot
        if reference is None:
          raise ValueError("missing Torch first-step reference")
        res["first_step"] = compare_step(reference, snapshot, tf32="tf32" in label)
        if label == "parakeet_batched_tf32":
          candidate_step = snapshot
        elif label == "jax_jit_tf32" and candidate_step is not None:
          pair = compare_step(snapshot, candidate_step, tf32=True)
          pair["reference"] = "jax_jit_tf32"
          row["parakeet_batched_tf32"]["first_step_vs_jax"] = pair
          candidate_step = None
        del snapshot
        if ref_loss0 is None:
          ref_loss0 = res["loss0"]
        elif abs(res["loss0"] - ref_loss0) > 1e-2:
          res["loss_mismatch_vs_ref"] = round(abs(res["loss0"] - ref_loss0), 5)
        row[label] = res
        print(
          f"  {label:26s}: {res['median_ms']:7.3f} ms (IQR {res['iqr_ms']:5.3f}) "
          f"compile={res['compile_s']:6.2f}s  loss {res['loss0']:.4f} -> {res['loss_end']:.4f}",
          flush=True,
        )
      except Exception as exc:
        row[label] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"  {label:26s}: ERROR {type(exc).__name__}: {exc}", flush=True)
    if reused_row:
      for r_label, r_data in reused_row.items():
        if r_label.startswith(("torch_", "jax_")) and r_label not in row:
          row[r_label] = r_data
    elif parakeet_only:
      row.pop("torch_eager_fp32", None)
    results["configs"][cfg.name] = row

  return results


def training_failures(results, baseline):
  """Check every published shape against its prior launch count and same-run JAX."""
  failures = []
  for cfg in DEFAULT_CONFIGS.values():
    row = results.get("configs", {}).get(cfg.name, {})
    candidate = row.get("parakeet_batched_tf32", {})
    reference = row.get("jax_jit_tf32", {})
    for name, arm in (("Parakeet", candidate), ("JAX", reference)):
      parity = arm.get("first_step", {})
      if arm.get("error") or arm.get("loss_mismatch_vs_ref") or parity.get("failed") != [] or parity.get("error"):
        failures.append(
          f"{cfg.name} {name}: {arm.get('error') or parity.get('error') or 'missing or failed correctness check'}"
        )
    direct = candidate.get("first_step_vs_jax", {})
    if direct.get("failed") != [] or direct.get("error"):
      failures.append(f"{cfg.name}: missing or failed direct gradient/update comparison")
    previous = (
      baseline.get("configs", {}).get(cfg.name, {}).get("parakeet_batched_tf32", {}).get("launches_per_step", 0)
    )
    count = candidate.get("launches_per_step", 0)
    if not 0 < count < previous:
      failures.append(f"{cfg.name}: required fewer launches, observed {count} versus {previous}")
    ours, theirs = candidate.get("median_ms", float("nan")), reference.get("median_ms", float("nan"))
    if not np.isfinite([ours, theirs]).all() or not 0 < ours < theirs:
      failures.append(f"{cfg.name}: Parakeet {ours:.3f} ms, JAX {theirs:.3f} ms")
  return failures


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--configs", nargs="+", choices=tuple(DEFAULT_CONFIGS), default=["small", "medium"])
  parser.add_argument("--steps", type=int, help="Timed steps (default 5, or the published count for --training-gate)")
  parser.add_argument("--no-mapped", action="store_true", help="Skip the per-sequence par.map variant")
  parser.add_argument("--no-host-adam", action="store_true", help="Skip the plain-Python Adam variant")
  parser.add_argument(
    "--compare-cuda-compilers",
    action="store_true",
    help="Benchmark Parakeet TF32 across direct PTX, NVRTC, and nvcc with fresh caches",
  )
  parser.add_argument(
    "--reuse-comparators-from",
    type=Path,
    default=None,
    help="With --compare-cuda-compilers, reuse PyTorch/JAX comparator rows from an existing nanogpt JSON",
  )
  parser.add_argument(
    "--training-gate",
    type=Path,
    help="Check all published A100 training shapes against JAX and a baseline suite bundle",
  )
  parser.add_argument("--output", type=Path, default=None)
  args = parser.parse_args(argv)

  baseline = None
  if args.training_gate:
    if args.device != "cuda" or args.compare_cuda_compilers:
      parser.error("--training-gate requires a CUDA training run")
    baseline = json.loads(args.training_gate.read_text())["stages"]["nanogpt"]
  results = run_benchmark(
    list(DEFAULT_CONFIGS) if baseline is not None else args.configs,
    device=args.device,
    steps=args.steps if args.steps is not None else (baseline["steps"] if baseline is not None else 5),
    include_mapped=not args.no_mapped,
    include_host_adam=not args.no_host_adam,
    compare_cuda_compilers=args.compare_cuda_compilers,
    paired_training=baseline is not None,
    reuse_comparators_from=args.reuse_comparators_from,
  )
  if baseline is not None:
    results["training_failures"] = training_failures(results, baseline)
  encoded = json.dumps(results, indent=2) + "\n"
  if args.output is not None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded)
    print(f"\nWrote {args.output}", flush=True)
  print("\nSUMMARY_JSON:" + json.dumps(results), flush=True)
  if results.get("training_failures"):
    raise SystemExit("\n".join(results["training_failures"]))


if __name__ == "__main__":
  main()
